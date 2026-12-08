"""D037: projection sau pooling trước router, và config/lane D037 (projection; ReLU trên MNLI)."""
from pathlib import Path
import unittest
from unittest.mock import patch

import torch
from transformers import BertConfig, BertModel

from src.models.factory import build_model
from src.models.heads.moe import MoEHead
from src.training.engine import build_l1_controller, create_optimizer_param_groups
from src.utils import load_config
from src.utils.config import flatten_hyperparameters

ROOT = Path(__file__).resolve().parents[1]
GROUPS = ROOT / "configs/groups/d037"


def head(**kwargs):
    options = dict(input_dim=4, num_labels=3, num_experts=4, top_k=2, expert_hidden_dim=6, dropout=0)
    options.update(kwargs)
    return MoEHead(**options)


def tiny_model(head_config):
    encoder = BertModel(BertConfig(vocab_size=30, hidden_size=8, intermediate_size=12, num_hidden_layers=1,
                                   num_attention_heads=2, pad_token_id=0, max_position_embeddings=32))
    config = {"backbone": "offline", "revision": None,
              "head": {"type": "moe", "pooling": "mean", "num_experts": 4, "expert_hidden_dim": 12, **head_config}}
    with patch("src.models.classifier.load_backbone", return_value=encoder):
        return build_model(config, num_labels=3)


class TestProjectionHead(unittest.TestCase):
    def test_default_adds_no_parameters_and_keeps_init(self):
        torch.manual_seed(0)
        plain = head()
        torch.manual_seed(0)
        explicit = head(projection_scope="none")
        torch.manual_seed(0)
        projected = head(projection_scope="moe")
        self.assertIsNone(plain.input_projection)
        self.assertEqual(plain.state_dict().keys(), explicit.state_dict().keys())
        extra = set(projected.state_dict()) - set(plain.state_dict())
        self.assertEqual(extra, {"input_projection.0.weight", "input_projection.0.bias"})
        for key, value in plain.state_dict().items():  # cùng seed: module cũ khởi tạo giống hệt
            torch.testing.assert_close(projected.state_dict()[key], value)

    def _manual(self, model, h, scope):
        z = torch.tanh(model.input_projection[0](h))
        router_in, expert_in = (z, z) if scope == "moe" else (z, h)
        weights, indices, probs = model.router(router_in)
        expected = torch.zeros_like(expert_in)
        for row in range(len(h)):
            for choice in range(indices.shape[1]):
                expected[row] += weights[row, choice] * model.experts[indices[row, choice]](expert_in[row])
        expected = expected + model.shared_expert(expert_in) + expert_in
        return model.classifier(expected), probs, indices

    def test_projection_equation_for_both_scopes(self):
        for scope in ("moe", "router"):
            with self.subTest(scope=scope):
                torch.manual_seed(1)
                model = head(projection_scope=scope, shared_expert=True, use_residual=True).eval()
                h = torch.randn(6, 4)
                logits, aux = model(h)
                expected, probs, indices = self._manual(model, h, scope)
                torch.testing.assert_close(logits, expected)
                torch.testing.assert_close(aux["probabilities"], probs)
                torch.testing.assert_close(aux["top_indices"], indices)

    def test_dropout_only_in_training(self):
        torch.manual_seed(2)
        model = head(projection_scope="moe", projection_dropout=0.5)
        h = torch.randn(64, 4)
        self.assertIsInstance(model.input_projection[-1], torch.nn.Dropout)
        model.eval()
        torch.testing.assert_close(model(h)[0], model(h)[0])
        model.train()
        self.assertFalse(torch.equal(model(h)[0], model(h)[0]))

    def test_activation_options(self):
        self.assertEqual(len(head(projection_scope="moe", projection_activation="none").input_projection), 2)
        self.assertIsInstance(head(projection_scope="moe", projection_activation="gelu").input_projection[1],
                              torch.nn.GELU)
        with self.assertRaises(ValueError):
            head(projection_scope="moe", projection_activation="softmax")
        with self.assertRaises(ValueError):
            head(projection_scope="experts")

    def test_relu_router_with_projection_backward(self):
        for scope in ("moe", "router"):
            with self.subTest(scope=scope):
                torch.manual_seed(3)
                model = head(router_selection="relu", top_k=None, target_sparsity=0.5, projection_scope=scope,
                             zero_fallback="argmax")
                logits, aux = model(torch.randn(16, 4))
                (torch.nn.functional.cross_entropy(logits, torch.arange(16) % 3) + aux["l1_loss"]).backward()
                self.assertGreater(model.input_projection[0].weight.grad.abs().sum().item(), 0)

    def test_model_config_and_optimizer_group(self):
        model = tiny_model({"projection": {"scope": "router", "dropout": 0.2}})
        self.assertEqual(model.head.projection_scope, "router")
        self.assertEqual(model.head.input_projection[-1].p, 0.2)
        groups = {g["name"]: {id(p) for p in g["params"]}
                  for g in create_optimizer_param_groups(model, {"learning_rate": 2e-5, "head_learning_rate": 1e-4,
                                                                 "router_learning_rate": 3e-5})}
        for parameter in model.head.input_projection.parameters():
            self.assertIn(id(parameter), groups["head"])
        self.assertIsNone(tiny_model({"projection": None}).head.input_projection)
        with self.assertRaises(ValueError):
            tiny_model({"projection": {"scope": "moe", "size": 256}})


class TestD037Configs(unittest.TestCase):
    # exp -> (top-2 tham chiếu của ô, phạm vi, cách huấn luyện)
    PROJECTION = {"exp-148": ("exp-078", "moe", "frozen"), "exp-149": ("exp-078", "router", "frozen"),
                  "exp-150": ("exp-054", "moe", "s1"), "exp-151": ("exp-054", "router", "s1"),
                  "exp-152": ("exp-055", "moe", "s2"), "exp-153": ("exp-055", "router", "s2"),
                  "exp-140": ("exp-082", "moe", "full"), "exp-141": ("exp-082", "router", "full"),
                  "exp-154": ("exp-051", "moe", "s1"), "exp-155": ("exp-051", "router", "s1"),
                  "exp-156": ("exp-052", "moe", "s2"), "exp-157": ("exp-052", "router", "s2"),
                  "exp-142": ("exp-084", "moe", "full"), "exp-143": ("exp-084", "router", "full")}
    RELU = {"exp-144": (0.5, None), "exp-145": (0.5, 1.0), "exp-146": (0.75, None), "exp-147": (0.75, 1.0)}
    RELU_ALLOWED = {"experiment_id", "model.head.router.selection", "model.head.router.top_k",
                    "model.head.router.target_sparsity", "model.head.router.zero_fallback",
                    "routing.relu_l1.alpha", "routing.relu_l1.lambda_init", "routing.relu_l1.lambda_max"}

    def test_lanes(self):
        runs, seen = set(), set()
        for group_path in sorted(GROUPS.glob("*.yaml")):
            names = {}
            for entry in load_config(group_path)["runs"]:
                path = (group_path.parent / entry["config"]).resolve()
                config = load_config(path)
                exp = config["experiment_id"]
                self.assertNotIn(entry["run_id"], runs)
                runs.add(entry["run_id"])
                self.assertEqual(entry["seed"], 42)  # screening; đợt seed chỉ sau khi chốt cấu hình
                with self.subTest(run=entry["run_id"], exp=exp):
                    if exp in self.PROJECTION:
                        base_id, scope, mode = self.PROJECTION[exp]
                        base = load_config(path.parent / f"{base_id}.yaml")
                        new, ref = flatten_hyperparameters(config), flatten_hyperparameters(base)
                        changed = {k for k in new.keys() | ref.keys() if new.get(k) != ref.get(k)}
                        self.assertEqual(changed, {"experiment_id", "model.head.projection.scope",
                                                   "model.head.projection.activation",
                                                   "model.head.projection.dropout"})
                        self.assertEqual(new["model.head.projection.scope"], scope)
                        self.assertEqual(config["model"]["freeze_backbone"], mode in {"frozen", "s1"})
                        self.assertIsNone(build_l1_controller(config))
                        if mode == "s2":
                            stage1 = names[entry["init_from"]]
                            self.assertEqual(self.PROJECTION[stage1][1:], (scope, "s1"))
                        else:
                            self.assertNotIn("init_from", entry)
                    else:
                        sparsity, cap = self.RELU[exp]
                        base = load_config(path.parent / "exp-059.yaml")
                        new, ref = flatten_hyperparameters(config), flatten_hyperparameters(base)
                        changed = {k for k in new.keys() | ref.keys() if new.get(k) != ref.get(k)}
                        self.assertLessEqual(changed, self.RELU_ALLOWED)
                        controller = build_l1_controller(config)
                        self.assertEqual((controller.target, controller.lambda_max), (sparsity, cap))
                        self.assertEqual(config["dataset"]["id"], "mnli")
                if "name" in entry:
                    names[entry["name"]] = exp
                seen.add(exp)
        self.assertEqual(seen, set(self.PROJECTION) | set(self.RELU))
        self.assertEqual(len(runs), 18)


if __name__ == "__main__":
    unittest.main()
