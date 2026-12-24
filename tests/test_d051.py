"""D051: đối chứng một MLP trên ANLI/MNLI, SST-2 đóng băng và router cố định trên ViHSD đóng băng."""
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
import unittest

from src.models.heads.moe import MoEHead
from src.utils import load_config
from src.utils.config import flatten_hyperparameters

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "configs/experiments"
POOLING, BALANCE, ROUTER_LR = "model.head.pooling", "routing.balance_loss_coef", "training.router_learning_rate"
MLP = {"model.head.num_experts", "model.head.expert_hidden_dim", "model.head.router.top_k"}
CHANGES = {"anli/exp-193": ("exp-179", {POOLING}), "anli/exp-194": ("exp-193", MLP), "anli/exp-195": ("exp-179", MLP),
           "mnli/exp-196": ("exp-172", MLP), "sst2/exp-197": ("exp-176", MLP | {BALANCE}),
           "sst2/exp-199": ("exp-174", {POOLING}), "sst2/exp-200": ("exp-199", MLP), "sst2/exp-201": ("exp-174", MLP),
           "vihsd/exp-202": ("exp-167", MLP | {BALANCE}), "vihsd/exp-203": ("exp-158", {BALANCE}),
           "vihsd/exp-204": ("exp-203", {ROUTER_LR})}
SEEDS = {**{name: range(42, 57) for name in CHANGES}, "mnli/exp-196": range(42, 52),
         "sst2/exp-198": range(42, 57), "sst2/exp-174": range(42, 57)}


@lru_cache(None)
def flat(name):
    return flatten_hyperparameters(load_config(EXPERIMENTS / f"{name}.yaml"))


def parameters(name):
    head = load_config(EXPERIMENTS / f"{name}.yaml")["model"]["head"]
    return sum(p.numel() for p in MoEHead(768, 3, num_experts=head["num_experts"], top_k=head["router"]["top_k"],
                                          expert_hidden_dim=head["expert_hidden_dim"],
                                          projection_scope=head["projection"]["scope"]).parameters())


class TestD051(unittest.TestCase):
    def test_each_config_changes_only_the_intended_factor(self):
        for name, (base, expected) in CHANGES.items():
            with self.subTest(name=name):
                old_name = f"{name.split('/')[0]}/{base}"
                new, old = flat(name), flat(old_name)
                self.assertEqual({k for k in new.keys() | old.keys() if new.get(k) != old.get(k)}, expected | {"experiment_id"})
                if MLP <= expected:
                    self.assertEqual(parameters(name), parameters(old_name))

    def test_frozen_sst2_original_shares_recipe_with_moe(self):
        original, moe = flat("sst2/exp-198"), flat("sst2/exp-174")
        different = {k for k in original.keys() | moe.keys() if original.get(k) != moe.get(k)}
        self.assertEqual({k for k in different if not k.startswith("model.head")},
                         # Cờ diagnostics chỉ ghi routing; head gốc không có router.
                         {"experiment_id", ROUTER_LR, "diagnostics.collect_model_diagnostics"})
        self.assertIs(original["model.freeze_backbone"], True)

    def test_lanes_cover_every_condition_and_seed_once(self):
        ids, seeds, lanes = [], defaultdict(list), defaultdict(set)
        for path in sorted((ROOT / "configs/groups/d051").glob("*.yaml")):
            group = load_config(path)
            self.assertIs(group["keep_checkpoints"], False)
            self.assertIs(group["evaluate_test"], True)
            for entry in group["runs"]:
                name = "/".join(Path(entry["config"]).with_suffix("").parts[-2:])
                self.assertTrue((path.parent / entry["config"]).resolve().is_file())
                ids.append(entry["run_id"])
                seeds[name].append(entry["seed"])
                regime = flat(name)["model.freeze_backbone"]
                lanes[name.split("/")[0], regime, entry["seed"]].add(path.stem)
        self.assertEqual(sorted(ids), [f"run-{n}" for n in range(1700, 1890)])
        self.assertEqual({k: sorted(v) for k, v in seeds.items()}, {k: list(v) for k, v in SEEDS.items()})
        self.assertEqual({len(v) for v in lanes.values()}, {1})

    def test_smoke_lanes_cover_every_config(self):
        names = ["/".join(Path(e["config"]).with_suffix("").parts[-2:])
                 for path in (ROOT / "configs/groups/d051_smoke").glob("*.yaml") for e in load_config(path)["runs"]]
        self.assertEqual(sorted(names), sorted(SEEDS))


if __name__ == "__main__":
    unittest.main()
