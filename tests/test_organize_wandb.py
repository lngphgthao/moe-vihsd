"""Kiểm tra đặt tên/group/tag run W&B offline, không gọi mạng."""

import contextlib
import io
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from scripts.organize_wandb import main
from src.utils.wandb_labels import run_labels


def config(**overrides):
    base = {
        "experiment_id": "exp-161", "seed": 57,
        "dataset": {"id": "vihsd"},
        "model": {"backbone": "vinai/phobert-base", "freeze_backbone": False,
                  "head": {"type": "moe", "num_experts": 4, "router": {"selection": "top_k", "top_k": 2},
                           "projection": {"scope": "moe", "input_dropout": 0.1}}},
        "training": {"smoke_test": False},
    }
    base.update(overrides)
    return base


def fake_run(run_id="r1", name="run-1201", tags=("colab",), cfg=None):
    return SimpleNamespace(id=run_id, name=name, group=None, tags=list(tags),
                           config=config() if cfg is None else cfg, update=Mock())


class TestRunLabels(unittest.TestCase):
    def test_moe_top2_projection_full_ft(self):
        name, group, tags = run_labels(config())
        self.assertEqual(name, "PhoBERT | MoE 4e top2 +proj(in-drop 0.1) | full FT | s57 | exp-161")
        self.assertEqual(group, "PhoBERT | MoE 4e top2 +proj(in-drop 0.1) | full FT | exp-161")
        self.assertIn("top2", tags)
        self.assertIn("full-ft", tags)

    def test_seeds_share_group_but_not_name(self):
        a, b = run_labels(config(seed=57)), run_labels(config(seed=58))
        self.assertEqual(a[1], b[1])
        self.assertNotEqual(a[0], b[0])

    def test_original_frozen_and_relu_and_two_stage(self):
        original = config(model={"backbone": "xlm-roberta-base", "freeze_backbone": True, "head": {"type": "original"}})
        self.assertIn("XLM-R | original | frozen", run_labels(original)[1])
        relu = config(model={"backbone": "vinai/phobert-base", "head": {
            "type": "moe", "num_experts": 8, "router": {"selection": "relu", "top_k": None}}})
        self.assertIn("MoE 8e ReLU | full FT", run_labels(relu)[1])
        stage2 = config(training={"initial_checkpoint": "runs/x/best.safetensors"})
        self.assertIn("two-stage s2", run_labels(stage2)[1])

    def test_smoke_runs_are_separated(self):
        name, group, tags = run_labels(config(profile="smoke"))
        self.assertTrue(name.startswith("[smoke] ") and group.startswith("[smoke] "))
        self.assertIn("smoke", tags)


class TestMain(unittest.TestCase):
    def run_main(self, runs, *extra):
        api = Mock()
        api.runs.return_value = runs
        with patch.dict("sys.modules", {"wandb": SimpleNamespace(Api=Mock(return_value=api))}), \
                contextlib.redirect_stdout(io.StringIO()):
            return main(["team/project", *extra])

    def test_dry_run_does_not_write(self):
        run = fake_run()
        self.assertEqual(self.run_main([run]), 0)
        run.update.assert_not_called()
        self.assertEqual(run.name, "run-1201")

    def test_apply_renames_groups_and_keeps_existing_tags(self):
        run = fake_run()
        self.assertEqual(self.run_main([run], "--apply"), 0)
        run.update.assert_called_once_with()
        self.assertTrue(run.name.startswith("PhoBERT | MoE 4e top2"))
        self.assertTrue(run.group and "s57" not in run.group)
        self.assertIn("colab", run.tags)
        self.assertIn("vihsd", run.tags)

    def test_idempotent_and_skips_runs_without_config(self):
        run = fake_run()
        self.run_main([run], "--apply")
        run.update.reset_mock()
        empty = fake_run("r2", cfg={})
        self.assertEqual(self.run_main([run, empty], "--apply"), 0)
        run.update.assert_not_called()
        empty.update.assert_not_called()


if __name__ == "__main__":
    unittest.main()
