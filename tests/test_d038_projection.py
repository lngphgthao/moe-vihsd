"""D038: dropout đầu vào của projection (dropout → Linear → tanh → dropout như head gốc) và lane D038."""
from pathlib import Path
import unittest
from unittest.mock import patch

import torch
from torch import nn
from transformers import BertConfig, BertModel

from src.models.factory import build_model
from src.models.heads.moe import MoEHead
from src.utils import load_config
from src.utils.config import flatten_hyperparameters

ROOT = Path(__file__).resolve().parents[1]
GROUPS = ROOT / "configs/groups/d038"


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


class FixedMask(nn.Module):
    """Thay dropout bằng mặt nạ cố định để kiểm tra vị trí áp dụng."""

    def __init__(self, mask):
        super().__init__()
        self.mask = mask

    def forward(self, x):
        return x * self.mask


class TestInputDropout(unittest.TestCase):
    def test_off_by_default_keeps_d037_behaviour(self):
        for scope in ("moe", "router"):
            with self.subTest(scope=scope):
                torch.manual_seed(0)
                old = head(projection_scope=scope, projection_dropout=0.3)
                torch.manual_seed(0)
                new = head(projection_scope=scope, projection_dropout=0.3, projection_input_dropout=0.0)
                self.assertIsNone(new.projection_input_dropout)
                self.assertEqual(old.state_dict().keys(), new.state_dict().keys())
                h = torch.randn(32, 4)
                for mode in ("eval", "train"):
                    getattr(old, mode)(), getattr(new, mode)()
                    torch.manual_seed(5)
                    expected = old(h)[0]
                    torch.manual_seed(5)
                    torch.testing.assert_close(new(h)[0], expected)

    def test_adds_no_parameters_and_eval_is_unchanged(self):
        torch.manual_seed(1)
        plain = head(projection_scope="moe")
        torch.manual_seed(1)
        dropped = head(projection_scope="moe", projection_input_dropout=0.1)
        self.assertEqual(plain.state_dict().keys(), dropped.state_dict().keys())
        self.assertIn("input_projection.0.weight", dropped.state_dict())
        dropped.load_state_dict(plain.state_dict())
        h = torch.randn(8, 4)
        torch.testing.assert_close(plain.eval()(h)[0], dropped.eval()(h)[0])

    def test_dropout_only_in_training(self):
        torch.manual_seed(2)
        model = head(projection_scope="moe", projection_input_dropout=0.5)
        h = torch.randn(64, 4)
        model.eval()
        torch.testing.assert_close(model(h)[0], model(h)[0])
        model.train()
        self.assertFalse(torch.equal(model(h)[0], model(h)[0]))

    def test_applied_before_linear_on_projection_branch_only(self):
        mask = torch.tensor([1.0, 0.0, 1.0, 0.0])
        h = torch.randn(6, 4)
        for scope in ("moe", "router"):
            with self.subTest(scope=scope):
                torch.manual_seed(3)
                model = head(projection_scope=scope, projection_input_dropout=0.5).eval()
                model.projection_input_dropout = FixedMask(mask)
                router_in, expert_in = model._project(h)
                torch.testing.assert_close(router_in, model.input_projection(h * mask))
                if scope == "moe":
                    torch.testing.assert_close(expert_in, router_in)
                else:
                    torch.testing.assert_close(expert_in, h)  # expert vẫn nhận h không dropout

    def test_validation(self):
        with self.assertRaises(ValueError):
            head(projection_scope="moe", projection_input_dropout=1.0)
        with self.assertRaises(ValueError):
            head(projection_scope="moe", projection_input_dropout=-0.1)
        with self.assertRaises(ValueError):
            head(projection_scope="none", projection_input_dropout=0.1)

    def test_model_config(self):
        model = tiny_model({"projection": {"scope": "moe", "input_dropout": 0.1}})
        self.assertEqual(model.head.projection_input_dropout.p, 0.1)
        self.assertIsNone(tiny_model({"projection": {"scope": "moe"}}).head.projection_input_dropout)
        with self.assertRaises(ValueError):
            tiny_model({"projection": {"scope": "moe", "input_drop": 0.1}})


class TestD038Configs(unittest.TestCase):
    # exp -> (config D037 phạm vi moe cùng ô, cách huấn luyện)
    EXPERIMENTS = {"exp-158": ("exp-148", "frozen"), "exp-159": ("exp-150", "s1"), "exp-160": ("exp-152", "s2"),
                   "exp-161": ("exp-140", "full"), "exp-162": ("exp-154", "s1"), "exp-163": ("exp-156", "s2"),
                   "exp-164": ("exp-142", "full")}
    # kiểm tra phụ pooling CLS: exp -> (exp D038 mean pooling cùng ô, cách huấn luyện)
    CLS = {"exp-165": ("exp-161", "full"), "exp-166": ("exp-164", "full"), "exp-167": ("exp-158", "frozen"),
           "exp-168": ("exp-159", "s1"), "exp-169": ("exp-160", "s2"), "exp-170": ("exp-162", "s1"),
           "exp-171": ("exp-163", "s2")}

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
                self.assertEqual(entry["seed"], 42)
                with self.subTest(run=entry["run_id"], exp=exp):
                    is_cls = exp in self.CLS
                    base_id, mode = self.CLS[exp] if is_cls else self.EXPERIMENTS[exp]
                    base = load_config(path.parent / f"{base_id}.yaml")
                    new, ref = flatten_hyperparameters(config), flatten_hyperparameters(base)
                    changed = {k for k in new.keys() | ref.keys() if new.get(k) != ref.get(k)}
                    self.assertEqual(changed, {"experiment_id", "model.head.pooling"} if is_cls else
                                     {"experiment_id", "model.head.projection.input_dropout"})
                    self.assertEqual(new["model.head.pooling"], "cls" if is_cls else "mean")
                    self.assertEqual(new["model.head.projection.input_dropout"], 0.1)
                    self.assertEqual(new["model.head.projection.scope"], "moe")
                    self.assertEqual(config["model"]["freeze_backbone"], mode in {"frozen", "s1"})
                    if mode == "s2":
                        stage1 = names[entry["init_from"]]
                        self.assertEqual({**self.EXPERIMENTS, **self.CLS}[stage1][1], "s1")
                        self.assertEqual(stage1 in self.CLS, is_cls)  # stage 2 CLS nhận stage 1 CLS
                        self.assertEqual(config["dataset"]["id"], load_config(
                            path.parent.parent / f"{config['dataset']['id']}/{stage1}.yaml")["dataset"]["id"])
                    else:
                        self.assertNotIn("init_from", entry)
                if "name" in entry:
                    names[entry["name"]] = exp
                seen.add(exp)
        self.assertEqual(seen, set(self.EXPERIMENTS) | set(self.CLS))
        self.assertEqual(sorted(runs), [f"run-{n}" for n in range(560, 574)])


if __name__ == "__main__":
    unittest.main()
