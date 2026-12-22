"""D050: router cố định, balance loss và pooling của MLP; mỗi config chỉ đổi đúng yếu tố đã định."""
from collections import defaultdict
from pathlib import Path
import unittest

import torch

from src.models.heads.moe import MoEHead
from src.training.engine import create_optimizer_param_groups
from src.utils import load_config
from src.utils.config import flatten_hyperparameters

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "configs/experiments"
BALANCE, ROUTER_LR, POOLING = "routing.balance_loss_coef", "training.router_learning_rate", "model.head.pooling"
CHANGES = {("vianli", "exp-187"): ("exp-166", {BALANCE}), ("vihsd", "exp-188"): ("exp-165", {BALANCE}),
           ("vianli", "exp-189"): ("exp-187", {ROUTER_LR}), ("vihsd", "exp-190"): ("exp-188", {ROUTER_LR}),
           ("vianli", "exp-191"): ("exp-182", {POOLING}), ("vihsd", "exp-192"): ("exp-183", {POOLING})}


class TestConfigs(unittest.TestCase):
    def test_each_config_changes_only_the_intended_factor(self):
        for (dataset, name), (base, expected) in CHANGES.items():
            with self.subTest(name=name):
                new = flatten_hyperparameters(load_config(EXPERIMENTS / dataset / f"{name}.yaml"))
                old = flatten_hyperparameters(load_config(EXPERIMENTS / dataset / f"{base}.yaml"))
                self.assertEqual({k for k in new.keys() | old.keys() if new.get(k) != old.get(k)},
                                 expected | {"experiment_id"})

    def test_lanes_cover_every_condition_and_seed_once(self):
        ids, seeds = [], defaultdict(list)
        for lane in sorted((ROOT / "configs/groups/d050").glob("*.yaml")):
            group = load_config(lane)
            self.assertIs(group["keep_checkpoints"], False)
            self.assertIs(group["evaluate_test"], True)
            heads = defaultdict(set)
            for entry in group["runs"]:
                config = load_config((lane.parent / entry["config"]).resolve())
                heads[entry["seed"]].add(config["experiment_id"])
                ids.append(entry["run_id"])
                seeds[config["experiment_id"]].append(entry["seed"])
            self.assertEqual({len(names) for names in heads.values()}, {3}, lane)
        self.assertEqual(sorted(ids), [f"run-{n}" for n in range(1540, 1675)])
        self.assertEqual(set(seeds), {name for _, name in CHANGES})
        for (dataset, name) in CHANGES:
            self.assertEqual(sorted(seeds[name]), list(range(42, 72 if dataset == "vianli" else 57)), name)


class Classifier(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = torch.nn.Linear(16, 16)
        self.classifier = MoEHead(16, 3, num_experts=4, top_k=2, expert_hidden_dim=8, projection_scope="moe")


class TestFixedRouter(unittest.TestCase):
    def test_router_weights_stay_at_initialization(self):
        training = load_config(EXPERIMENTS / "vianli/exp-189.yaml")["training"]
        self.assertEqual(float(training["weight_decay"]), 0.0)
        torch.manual_seed(0)
        model = Classifier()
        groups = create_optimizer_param_groups(model, training)
        self.assertEqual({g["name"]: g["lr"] for g in groups}["router"], 0.0)
        before = {name: value.detach().clone() for name, value in model.named_parameters()}
        optimizer = torch.optim.AdamW(groups, weight_decay=float(training["weight_decay"]))
        for _ in range(3):
            optimizer.zero_grad()
            sum((p ** 2).sum() + p.sum() for p in model.parameters()).backward()
            optimizer.step()
        for name, value in model.named_parameters():
            is_router = "router" in name.split(".")
            self.assertEqual(torch.equal(value, before[name]), is_router, name)


if __name__ == "__main__":
    unittest.main()
