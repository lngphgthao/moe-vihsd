"""D035: top-1 kiểu Switch, router ReLU (L1 có cân bằng tải, λ thích nghi) và hợp đồng aux dạng dày."""
from pathlib import Path
import unittest
from unittest.mock import patch

import torch
from transformers import BertConfig, BertModel

from src.models.factory import build_model
from src.models.heads.moe import MoEHead
from src.models.heads.router import ReLURouter, TopKRouter
from src.training.diagnostics import collect_model_diagnostics
from src.training.engine import AdaptiveL1Controller, build_l1_controller, train_epoch
from src.utils import load_config

ROOT = Path(__file__).resolve().parents[1]


def relu_head(**kwargs):
    options = dict(input_dim=4, num_labels=3, num_experts=4, expert_hidden_dim=6, dropout=0,
                   router_selection="relu", target_sparsity=0.5, top_k=None)
    options.update(kwargs)
    return MoEHead(**options)


def set_router(head, weight, bias):
    with torch.no_grad():
        head.router.projection.weight.copy_(torch.as_tensor(weight, dtype=torch.float))
        head.router.projection.bias.copy_(torch.as_tensor(bias, dtype=torch.float))


class TestTopOneSwitch(unittest.TestCase):
    def _router_grad(self, normalize):
        torch.manual_seed(0)
        head = MoEHead(input_dim=4, num_labels=3, num_experts=4, top_k=1, expert_hidden_dim=6,
                       dropout=0, normalize_weights=normalize)
        logits, _ = head(torch.randn(8, 4))
        torch.nn.functional.cross_entropy(logits, torch.arange(8) % 3).backward()  # chỉ task loss
        return head.router.projection.weight.grad

    def test_normalized_top1_gives_router_no_task_gradient(self):
        # w = p / p: đạo hàm theo p bằng 0 về mặt toán, chỉ còn sai số làm tròn (~1e-10).
        grad = self._router_grad(normalize=True)
        self.assertTrue(grad is None or float(grad.abs().max()) < 1e-7)

    def test_switch_top1_gives_router_task_gradient(self):
        grad = self._router_grad(normalize=False)
        self.assertIsNotNone(grad)
        self.assertGreater(float(grad.abs().max()), 1e-3)

    def test_switch_weights_are_selected_softmax_probabilities(self):
        router = TopKRouter(4, 4, top_k=2, normalize_weights=False)
        weights, indices, probs = router(torch.randn(5, 4))
        torch.testing.assert_close(weights, probs.gather(1, indices))
        default = TopKRouter(4, 4, top_k=2)
        self.assertTrue(default.normalize_weights)

    def test_topk_aux_has_dense_gates(self):
        head = MoEHead(input_dim=4, num_labels=3, num_experts=4, top_k=2, expert_hidden_dim=6, dropout=0)
        _, aux = head(torch.randn(5, 4))
        self.assertEqual(tuple(aux["gates"].shape), (5, 4))
        torch.testing.assert_close(aux["gates"].gather(1, aux["top_indices"]), aux["routing_weights"])
        self.assertTrue(torch.equal(aux["active_mask"].sum(-1), torch.full((5,), 2)))
        self.assertTrue(torch.equal(aux["active_mask"], aux["gates"] > 0))


class TestReLURouter(unittest.TestCase):
    def test_gates_output_equation_and_variable_active_count(self):
        torch.manual_seed(1)
        head = relu_head()
        set_router(head, torch.eye(4), torch.zeros(4))  # gate_e = ReLU(h_e)
        h = torch.tensor([[1., -1., 2., -3.], [-1., -1., -1., 0.5], [1., 1., 1., 1.]])
        logits, aux = head(h)
        torch.testing.assert_close(aux["gates"], torch.relu(h))
        self.assertEqual(aux["active_mask"].sum(-1).tolist(), [2, 1, 4])
        expected = torch.zeros_like(h)
        for row in range(len(h)):
            for e in range(4):
                if h[row, e] > 0:
                    expected[row] = expected[row] + h[row, e] * head.experts[e](h[row])
        torch.testing.assert_close(logits, head.classifier(expected))
        self.assertIsNone(head.top_k)
        torch.testing.assert_close(aux["probabilities"].sum(-1), torch.ones(3))
        self.assertAlmostEqual(float(aux["sparsity"]), 1 - 7 / 12, places=6)

    def test_zero_active_example_without_and_with_fallback(self):
        h = torch.tensor([[-1., -2., -3., -0.5], [1., -1., -1., -1.]])
        plain = relu_head()
        set_router(plain, torch.eye(4), torch.zeros(4))
        logits, aux = plain(h)
        self.assertAlmostEqual(float(aux["zero_active_fraction"]), 0.5)
        torch.testing.assert_close(logits[0], plain.classifier.bias)  # chỉ còn bias
        self.assertFalse(aux["fallback_mask"].any())

        fallback = relu_head(zero_fallback="argmax")
        fallback.load_state_dict(plain.state_dict())
        logits, aux = fallback(h)
        self.assertEqual(aux["fallback_mask"].tolist(), [True, False])
        self.assertEqual(aux["gates"][0].tolist(), [0., 0., 0., 1.])  # logit lớn nhất là -0.5
        torch.testing.assert_close(logits[0], fallback.classifier(fallback.experts[3](h[0])))
        # Gate fallback là hằng: example đó không gửi gradient tới router.
        logits[0].sum().backward()
        self.assertEqual(float(fallback.router.projection.weight.grad.abs().sum()), 0.0)

    def test_load_balanced_l1_matches_formula_and_f_is_detached(self):
        router = ReLURouter(3, 4, target_sparsity=0.75)  # k = 1
        raw = torch.tensor([[0.5, 0., 0., 0.2], [0.3, 0., 0.1, 0.]], requires_grad=True)
        loss = router.l1_loss(raw)
        counts = torch.tensor([2., 0., 1., 1.])
        f = 4 / (1 * 2) * counts
        torch.testing.assert_close(loss, (raw.detach() * f).sum(-1).mean())
        loss.backward()
        torch.testing.assert_close(raw.grad, (f / 2).expand(2, 4))

    def test_invalid_relu_settings(self):
        with self.assertRaises(ValueError):
            ReLURouter(3, 4, target_sparsity=1.0)
        with self.assertRaises(ValueError):
            ReLURouter(3, 4, target_sparsity=0.5, zero_fallback="random")
        with self.assertRaises(ValueError):
            relu_head(target_sparsity=None)


class TestAdaptiveL1Controller(unittest.TestCase):
    def test_lambda_moves_toward_target(self):
        controller = AdaptiveL1Controller(0.5, alpha=1.2, lambda_init=1e-8)
        controller.update(0.25)
        self.assertAlmostEqual(controller.value, 1.2e-8)
        controller.update(0.75)
        self.assertAlmostEqual(controller.value, 1e-8)
        controller.update(0.5)
        self.assertAlmostEqual(controller.value, 1e-8)
        self.assertEqual(controller.updates, 3)
        capped = AdaptiveL1Controller(0.5, alpha=2.0, lambda_init=0.5, lambda_max=1.0)
        capped.update(0.0)
        capped.update(0.0)
        self.assertEqual(capped.value, 1.0)
        capped.update(1.0)
        self.assertEqual(capped.value, 0.5)
        self.assertIsNone(AdaptiveL1Controller(0.5).lambda_max)
        for bad in [dict(alpha=1.0), dict(lambda_init=0.0), dict(lambda_init=1.0, lambda_max=0.5)]:
            with self.assertRaises(ValueError):
                AdaptiveL1Controller(0.5, **bad)

    def test_build_controller_validates_config(self):
        relu = {"model": {"head": {"type": "moe", "router": {"selection": "relu", "target_sparsity": 0.75}}},
                "routing": {"balance_loss_coef": 0.0}}
        controller = build_l1_controller(relu)
        self.assertEqual((controller.target, controller.alpha, controller.value, controller.lambda_max),
                         (0.75, 1.2, 1e-8, None))
        capped = build_l1_controller({**relu, "routing": {"balance_loss_coef": 0.0, "relu_l1": {"lambda_max": 1.0}}})
        self.assertEqual(capped.lambda_max, 1.0)
        with self.assertRaises(ValueError):
            build_l1_controller({**relu, "routing": {"balance_loss_coef": 0.1}})
        with self.assertRaises(ValueError):
            build_l1_controller({**relu, "routing": {"balance_loss_coef": 0.0, "relu_l1": {"beta": 1}}})
        topk = {"model": {"head": {"type": "moe", "router": {"selection": "top_k", "top_k": 2}}},
                "routing": {"balance_loss_coef": 0.1}}
        self.assertIsNone(build_l1_controller(topk))
        with self.assertRaises(ValueError):
            build_l1_controller({**topk, "routing": {"relu_l1": {"alpha": 1.2}}})


class _HeadModel(torch.nn.Module):
    """Model tối giản có encoder giả để chạy train_epoch trên CPU."""

    def __init__(self, head):
        super().__init__()
        self.encoder = torch.nn.Embedding(10, 4)
        self.head = head

    def forward(self, input_ids, attention_mask, token_type_ids=None):
        return self.head(self.encoder(input_ids).mean(1))


def _batches(n=4):
    generator = torch.Generator().manual_seed(0)
    return [{"input_ids": torch.randint(0, 10, (6, 3), generator=generator),
             "attention_mask": torch.ones(6, 3, dtype=torch.long),
             "labels": torch.arange(6) % 3} for _ in range(n)]


class TestTrainEpochWithReLU(unittest.TestCase):
    def _run(self, controller, **kwargs):
        torch.manual_seed(0)
        model = _HeadModel(relu_head())
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        config = {"training": {"loss_type": "cross_entropy"}}
        return train_epoch(model, _batches(), optimizer, torch.device("cpu"), 0.0, 1, 1, config,
                           ["a", "b", "c"], l1_controller=controller, **kwargs)

    def test_controller_updates_each_step_and_metrics_logged(self):
        controller = AdaptiveL1Controller(0.75, lambda_init=1e-8)
        metrics = self._run(controller)
        self.assertEqual(controller.updates, 4)
        for key in ("l1_loss", "weighted_l1_loss", "relu_l1_lambda", "sparsity", "zero_active_fraction",
                    "active_experts_mean", "target_sparsity"):
            self.assertIn(key, metrics)
        self.assertEqual(metrics["relu_l1_lambda"], controller.value)
        self.assertTrue(0.0 <= metrics["sparsity"] <= 1.0)

    def test_skipped_fp16_step_does_not_update_lambda(self):
        class Scaler:
            def scale(self, loss):
                return loss

            def unscale_(self, optimizer):
                pass

            def step(self, optimizer):
                pass

            def update(self):
                pass

        controller = AdaptiveL1Controller(0.75)
        with patch("torch.nn.utils.clip_grad_norm_", return_value=torch.tensor(float("inf"))):
            self._run(controller, scaler=Scaler())
        self.assertEqual(controller.updates, 0)

    def test_missing_l1_loss_is_an_error(self):
        model = _HeadModel(MoEHead(input_dim=4, num_labels=3, num_experts=4, top_k=2, expert_hidden_dim=6))
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        with self.assertRaises(ValueError):
            train_epoch(model, _batches(1), optimizer, torch.device("cpu"), 0.0, 1, 1,
                        {"training": {"loss_type": "cross_entropy"}}, ["a", "b", "c"],
                        l1_controller=AdaptiveL1Controller(0.5))


class TestDiagnosticsVariableExperts(unittest.TestCase):
    def test_relu_assignment_counts_and_zero_active(self):
        class Fixed(torch.nn.Module):
            def forward(self, **inputs):
                gates = torch.tensor([[0.5, 0.5, 0.], [0., 0., 0.], [0., 1., 2.]])
                active = gates > 0
                totals = gates.sum(-1, keepdim=True)
                probs = torch.where(totals > 0, gates / totals.clamp_min(1e-12), torch.zeros_like(gates))
                return torch.zeros(3, 2), {"probabilities": probs, "gates": gates, "active_mask": active}

        batch = {"input_ids": torch.ones(3, 2, dtype=torch.long), "attention_mask": torch.ones(3, 2),
                 "labels": torch.tensor([0, 0, 1])}
        result = collect_model_diagnostics(Fixed(), [batch], "cpu", ["a", "b"])
        a, b = result["by_class"]["a"], result["by_class"]["b"]
        self.assertEqual(a["assignment_counts"], [1, 1, 0])
        self.assertAlmostEqual(a["zero_active_fraction"], 0.5)
        self.assertAlmostEqual(a["active_experts_mean"], 1.0)
        self.assertAlmostEqual(a["routing_entropy"], float(torch.log(torch.tensor(2.))), places=6)
        self.assertEqual(b["assignment_counts"], [0, 1, 1])


class TestConfigs(unittest.TestCase):
    def _model(self, router):
        encoder = BertModel(BertConfig(vocab_size=30, hidden_size=8, intermediate_size=12, num_hidden_layers=1,
                                       num_attention_heads=2, pad_token_id=0, max_position_embeddings=32))
        config = {"backbone": "offline", "head": {"type": "moe", "pooling": "mean", "num_experts": 4,
                                                  "expert_hidden_dim": 12, "dropout": 0.0, "router": router}}
        with patch("src.models.classifier.load_backbone", return_value=encoder):
            return build_model(config, num_labels=3)

    def test_router_key_validation(self):
        relu = {"scoring": "linear", "selection": "relu", "target_sparsity": 0.5}
        self.assertEqual(self._model(relu).head.router_selection, "relu")
        # top_k kế thừa từ base_config có thể đặt null.
        self.assertIsNone(self._model({**relu, "top_k": None}).head.top_k)
        for bad in [{**relu, "top_k": 2}, {**relu, "normalize_weights": False},
                    {"selection": "top_k", "top_k": 2, "target_sparsity": 0.5}]:
            with self.subTest(router=bad), self.assertRaises(ValueError):
                self._model(bad)
        switch = self._model({"selection": "top_k", "top_k": 1, "normalize_weights": False})
        self.assertFalse(switch.head.router.normalize_weights)

    def test_locked_d034_configs_keep_pre_d035_behaviour(self):
        for dataset, exp in [("vihsd", "exp-082"), ("vianli", "exp-084")]:
            with self.subTest(exp=exp):
                config = load_config(ROOT / "configs/experiments" / dataset / f"{exp}.yaml")
                router = config["model"]["head"]["router"]
                self.assertEqual(set(router), {"scoring", "selection", "top_k"})
                self.assertIsNone(build_l1_controller(config))
                model = self._model(router)
                self.assertTrue(model.head.router.normalize_weights)
                self.assertEqual(set(model.state_dict()) - {k for k in model.state_dict() if k.startswith("backbone.")},
                                 {f"head.{k}" for k in MoEHead(8, 3, 4, 2, 12).state_dict()})


class TestScreeningConfigs(unittest.TestCase):
    """Config screening D035: chỉ khác cấu hình MoE khóa ở router, regularizer và (biến thể c) router LR."""

    ALLOWED = {"experiment_id", "model.head.router.selection", "model.head.router.top_k",
               "model.head.router.target_sparsity", "model.head.router.zero_fallback",
               "routing.balance_loss_coef", "routing.relu_l1.alpha", "routing.relu_l1.lambda_init",
               "routing.relu_l1.lambda_max", "training.router_learning_rate"}

    def test_screening_configs(self):
        from src.utils.config import flatten_hyperparameters
        seen = []
        for lane in ("a0", "a1"):
            group = load_config(ROOT / "configs/groups/d035" / f"{lane}.yaml")
            for entry in group["runs"]:
                path = (ROOT / "configs/groups/d035" / entry["config"]).resolve()
                config = load_config(path)
                base = load_config(path.parent / ("exp-082.yaml" if path.parent.name == "vihsd" else "exp-084.yaml"))
                new, ref = flatten_hyperparameters(config), flatten_hyperparameters(base)
                with self.subTest(config=path.name):
                    changed = {k for k in new.keys() | ref.keys() if new.get(k) != ref.get(k)}
                    self.assertLessEqual(changed, self.ALLOWED)
                    self.assertEqual(entry["seed"], 42)
                    controller = build_l1_controller(config)
                    self.assertEqual(controller.target, 0.5 if lane == "a0" else 0.75)
                    self.assertEqual(config["model"]["head"]["router"]["zero_fallback"], "argmax")
                    self.assertEqual(self._head(config).router_selection, "relu")
                    seen.append((config["experiment_id"], entry["run_id"], controller.lambda_max,
                                 config["training"]["router_learning_rate"]))
        self.assertEqual(len({s[0] for s in seen}), 12)
        self.assertEqual(len({s[1] for s in seen}), 12)
        variants = {(cap, lr) for _, _, cap, lr in seen}
        self.assertEqual(variants, {(None, 3.0e-05), (1.0, 3.0e-05), (1.0, 1.0e-04)})

    def _head(self, config):
        encoder = BertModel(BertConfig(vocab_size=30, hidden_size=8, intermediate_size=12, num_hidden_layers=1,
                                       num_attention_heads=2, pad_token_id=0, max_position_embeddings=32))
        with patch("src.models.classifier.load_backbone", return_value=encoder):
            return build_model({**config["model"], "backbone": "offline", "revision": None}, num_labels=3).head


class TestTopOneSwitchConfigs(unittest.TestCase):
    """Lane top-1 D035: mỗi config chỉ khác top-2 tham chiếu ở router; stage 2 khởi tạo từ stage 1 top-1."""

    REFERENCES = {"exp-125": "exp-078", "exp-126": "exp-054", "exp-127": "exp-055", "exp-128": "exp-082",
                  "exp-129": "exp-051", "exp-130": "exp-052", "exp-131": "exp-084", "exp-132": "exp-067",
                  "exp-133": "exp-060", "exp-134": "exp-061", "exp-135": "exp-096", "exp-136": "exp-065",
                  "exp-137": "exp-059", "exp-138": "exp-066", "exp-139": "exp-045"}
    STAGE_PAIRS = {"exp-127": "exp-126", "exp-130": "exp-129", "exp-134": "exp-133"}

    def test_top1_lanes(self):
        from src.utils.config import flatten_hyperparameters
        seen_exp, seen_runs = set(), set()
        for lane in ("b0", "b1", "c0", "c1"):
            group_path = ROOT / "configs/groups/d035_top1" / f"{lane}.yaml"
            group = load_config(group_path)
            names = {}
            for entry in group["runs"]:
                path = (group_path.parent / entry["config"]).resolve()
                config = load_config(path)
                exp = config["experiment_id"]
                reference = load_config(path.parent / f"{self.REFERENCES[exp]}.yaml")
                new, ref = flatten_hyperparameters(config), flatten_hyperparameters(reference)
                with self.subTest(config=exp):
                    changed = {k for k in new.keys() | ref.keys() if new.get(k) != ref.get(k)}
                    self.assertEqual(changed, {"experiment_id", "model.head.router.top_k",
                                               "model.head.router.normalize_weights"})
                    self.assertEqual((new["model.head.router.top_k"], ref["model.head.router.top_k"]), (1, 2))
                    self.assertIs(new["model.head.router.normalize_weights"], False)
                    self.assertEqual(entry["seed"], 42)
                    if exp in self.STAGE_PAIRS:
                        self.assertEqual(names[entry["init_from"]], self.STAGE_PAIRS[exp])
                        self.assertFalse(config["model"]["freeze_backbone"])
                if "name" in entry:
                    names[entry["name"]] = exp
                seen_exp.add(exp)
                seen_runs.add(entry["run_id"])
        self.assertEqual(seen_exp, set(self.REFERENCES))
        self.assertEqual(len(seen_runs), 15)


if __name__ == "__main__":
    unittest.main()
