"""Contract của group cặp config PhoBERT gốc; không chạy notebook hay GPU."""
from copy import deepcopy
from pathlib import Path
import unittest

from src.training.engine import apply_training_profile
from src.utils import apply_overrides, load_config

ROOT = Path(__file__).resolve().parents[1]
PAIR_CONFIGS = [
    "../experiments/vianli/exp-010.yaml",
    "../experiments/vihsd/exp-011.yaml",
]
PAIR_GROUPS = {
    "phobert_original_pair_baseline.yaml": (False, True, ["run-022", "run-025"]),
}


class TestNotebookWorkflows(unittest.TestCase):
    def test_pair_groups_resolve_to_the_two_phobert_original_configs(self):
        for filename, (smoke, wandb_enabled, run_ids) in PAIR_GROUPS.items():
            path = ROOT / "configs/groups" / filename
            group = load_config(path)
            self.assertEqual([entry["config"] for entry in group["runs"]], PAIR_CONFIGS)
            self.assertEqual([entry["seed"] for entry in group["runs"]], [42, 42])
            self.assertEqual([entry["run_id"] for entry in group["runs"]], run_ids)
            overrides = [
                f"{key}={str(value).lower()}"
                for key, value in group.get("overrides", {}).items()
            ]
            for entry, experiment_id in zip(group["runs"], ("exp-010", "exp-011")):
                config = load_config(path.parent / entry["config"])
                config = apply_overrides(config, overrides)
                self.assertEqual(config["experiment_id"], experiment_id)
                self.assertEqual(config["logging"]["use_wandb"], wandb_enabled)
                for smoke in (True, False):
                    profiled = deepcopy(config)
                    self.assertEqual(apply_training_profile(profiled, smoke), smoke)
                    training = profiled["training"]
                    self.assertEqual((training["epochs"], training["max_train_samples"],
                                      training["max_eval_samples"]),
                                     (1, 64, 32) if smoke else (7, None, None))
