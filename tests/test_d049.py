"""D049: config đối chứng RQ2, lane theo quota và dọn checkpoint sau test."""
import os
from collections import defaultdict
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import yaml

from scripts.run_group import run_group
from src.models.heads.moe import MoEHead
from src.utils import load_config
from src.utils.config import flatten_hyperparameters

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "configs/experiments"
LANES = [path for group in ("d049", "d049_sat", "d049_colab")
         for path in sorted((ROOT / "configs/groups" / group).glob("[abcf][0-9]*.yaml"))]
MLP = {"model.head.num_experts", "model.head.expert_hidden_dim", "model.head.router.top_k", "routing.balance_loss_coef"}
CHANGES = {("vianli", "exp-180"): ("exp-050", {"training.head_learning_rate"}),
           ("vihsd", "exp-181"): ("exp-053", {"training.head_learning_rate"}),
           ("vianli", "exp-182"): ("exp-166", MLP), ("vihsd", "exp-183"): ("exp-165", MLP),
           ("vihsd", "exp-184"): ("exp-158", MLP), ("sst2", "exp-185"): ("exp-176", {"model.head.pooling"}),
           ("sst2", "exp-186"): ("exp-185", MLP)}


def parameters(config):
    head = config["model"]["head"]
    projection = head["projection"]
    model = MoEHead(768, 3, num_experts=head["num_experts"], top_k=head["router"]["top_k"],
                    expert_hidden_dim=head["expert_hidden_dim"], projection_scope=projection["scope"])
    return sum(p.numel() for p in model.parameters())


class TestConfigs(unittest.TestCase):
    def test_each_config_changes_only_the_intended_factor(self):
        for (dataset, name), (base, expected) in CHANGES.items():
            with self.subTest(name=name):
                new = load_config(EXPERIMENTS / dataset / f"{name}.yaml")
                old = load_config(EXPERIMENTS / dataset / f"{base}.yaml")
                a, b = flatten_hyperparameters(new), flatten_hyperparameters(old)
                self.assertEqual({k for k in a.keys() | b.keys() if a.get(k) != b.get(k)}, expected | {"experiment_id"})
                if expected == MLP:
                    self.assertEqual(parameters(new), parameters(old))

    def test_lanes_cover_every_condition_and_seed_once(self):
        ids, seeds = [], defaultdict(list)
        for lane in LANES:
            group = load_config(lane)
            self.assertIs(group["keep_checkpoints"], False)
            self.assertIs(group["evaluate_test"], True)
            heads = defaultdict(set)
            for entry in group["runs"]:
                heads[entry["seed"]].add(entry["config"])
                ids.append(entry["run_id"])
                seeds[load_config((lane.parent / entry["config"]).resolve())["experiment_id"]].append(entry["seed"])
            # Mọi head của một seed nằm cùng lane, tức cùng máy.
            self.assertEqual(len({frozenset(configs) for configs in heads.values()}), 1, lane)
        self.assertEqual(len(LANES), 20)
        self.assertEqual(sorted(ids), [f"run-{n}" for n in range(1300, 1540)])
        full = {"exp-180", "exp-181", "exp-182", "exp-183", "exp-165", "exp-166"}
        self.assertEqual(set(seeds), full | {"exp-184", "exp-167", "exp-185", "exp-186"})
        for name, values in seeds.items():
            self.assertEqual(sorted(values), list(range(42, 72 if name in full else 57)), name)


class TestCheckpointCleanup(unittest.TestCase):
    def run_once(self, root, evaluate, profile="full", **group):
        config = str(EXPERIMENTS / "sst2/exp-186.yaml")
        path = root / "group.yaml"
        path.write_text(yaml.safe_dump({"evaluate_test": True, "runs": [
            {"run_id": "run-900", "config": config, "seed": 42}], **group}), encoding="utf-8")
        run_dir = root / "runs/run-900"

        def train(argv):
            (run_dir / "checkpoints").mkdir(parents=True)
            (run_dir / "checkpoints/best.safetensors").write_bytes(b"x")
            (run_dir / "resolved_config.yaml").write_text(f"profile: {profile}\n")
            return run_dir

        def write_test(_):
            (run_dir / "evaluation").mkdir()
            (run_dir / "evaluation/test.json").write_text("{}")
            return {"macro_f1": .5, "accuracy": .6, "weighted_f1": .7}

        with patch.dict(os.environ, {"RUNS_DIR": str(root / "runs")}), patch("train.main", side_effect=train), \
             patch("evaluate.evaluate_run", side_effect=write_test if evaluate else RuntimeError("test failed")):
            run_group(path, profile == "smoke", tracker=root / "tracker.csv")
        return run_dir / "checkpoints/best.safetensors"

    def test_removed_only_when_requested_and_tested(self):
        with tempfile.TemporaryDirectory() as directory:
            self.assertTrue(self.run_once(Path(directory), True).exists())
        with tempfile.TemporaryDirectory() as directory:
            self.assertFalse(self.run_once(Path(directory), True, keep_checkpoints=False).exists())
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(RuntimeError, "test failed"):
                self.run_once(Path(directory), False, keep_checkpoints=False)
            self.assertTrue((Path(directory) / "runs/run-900/checkpoints/best.safetensors").exists())

    def test_smoke_checkpoint_removed_without_test(self):
        # Smoke và bench không chấm test; giữ checkpoint làm đầy /kaggle/working (D050, version 92 và 93).
        for evaluate_test in (True, False):
            with self.subTest(evaluate_test=evaluate_test), tempfile.TemporaryDirectory() as directory:
                checkpoint = self.run_once(Path(directory), False, "smoke", keep_checkpoints=False,
                                           evaluate_test=evaluate_test)
                self.assertFalse(checkpoint.exists())
        with tempfile.TemporaryDirectory() as directory:
            self.assertTrue(self.run_once(Path(directory), False, "smoke").exists())

    def test_rejects_two_stage(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "group.yaml"
            path.write_text(yaml.safe_dump({"keep_checkpoints": False, "runs": [{"init_from": "s1"}]}))
            with self.assertRaisesRegex(ValueError, "keep_checkpoints"):
                run_group(path, False)


if __name__ == "__main__":
    unittest.main()
