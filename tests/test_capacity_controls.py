"""Kiểm tra offline control dung lượng P2 (C1/C2/C3 full FT) khớp MoE tham chiếu."""
from pathlib import Path
import unittest

from src.models.heads.moe import MoEHead
from src.utils import load_config
from src.utils.config import flatten_hyperparameters

ROOT = Path(__file__).resolve().parents[1]
HIDDEN = 768  # PhoBERT-base
LABELS = 3
# (dataset, control, MoE tham chiếu, H của control)
CONTROLS = [
    ("vihsd", "exp-107", "exp-082", 512), ("vihsd", "exp-108", "exp-082", 2051),
    ("vihsd", "exp-109", "exp-082", 1026), ("vianli", "exp-110", "exp-084", 512),
    ("vianli", "exp-111", "exp-084", 2051), ("vianli", "exp-112", "exp-084", 1026),
]
ALLOWED_DIFF = {"experiment_id", "model.head.num_experts", "model.head.router.top_k",
                "model.head.expert_hidden_dim", "routing.balance_loss_coef"}


def head_counts(num_experts, top_k, hidden_dim):
    """Tổng tham số head và tham số dùng cho một example (router + k expert + classifier)."""
    head = MoEHead(HIDDEN, LABELS, num_experts=num_experts, top_k=top_k, expert_hidden_dim=hidden_dim)
    total = sum(p.numel() for p in head.parameters())
    per_expert = sum(p.numel() for p in head.experts[0].parameters())
    fixed = sum(p.numel() for p in (*head.router.parameters(), *head.classifier.parameters()))
    return total, fixed + top_k * per_expert


class TestCapacityControls(unittest.TestCase):
    def test_controls_change_only_head_capacity(self):
        for dataset, control, reference, hidden in CONTROLS:
            with self.subTest(control=control):
                folder = ROOT / "configs/experiments" / dataset
                ref = flatten_hyperparameters(load_config(folder / f"{reference}.yaml"))
                new = flatten_hyperparameters(load_config(folder / f"{control}.yaml"))
                changed = {k for k in ref.keys() | new.keys() if ref.get(k) != new.get(k)}
                self.assertLessEqual(changed, ALLOWED_DIFF)
                self.assertEqual(new["model.head.num_experts"], 1)
                self.assertEqual(new["model.head.router.top_k"], 1)
                self.assertEqual(new["model.head.expert_hidden_dim"], hidden)
                self.assertEqual(new["routing.balance_loss_coef"], 0.0)

    def test_parameter_matching(self):
        moe_total, moe_active = head_counts(4, 2, 512)
        c2_total, _ = head_counts(1, 1, 2051)
        c3_total, _ = head_counts(1, 1, 1026)
        self.assertEqual(c2_total, moe_total)              # khớp tổng tham số head
        self.assertLessEqual(abs(c3_total - moe_active), 1)  # khớp tham số kích hoạt/example


if __name__ == "__main__":
    unittest.main()
