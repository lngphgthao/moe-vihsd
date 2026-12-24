"""D052: số expert được chọn (k), router ReLU và số expert (E); mỗi config chỉ đổi đúng yếu tố đã định."""
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
import unittest

from scripts.analyze_paired import COMPARISONS
from src.models.heads.moe import MoEHead
from src.utils import load_config
from src.utils.config import flatten_hyperparameters

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "configs/experiments"
ROUTER = "model.head.router."
TOP_K, NORMALIZE, BALANCE = ROUTER + "top_k", ROUTER + "normalize_weights", "routing.balance_loss_coef"
EXPERTS, HIDDEN = "model.head.num_experts", "model.head.expert_hidden_dim"
RELU = {ROUTER + "selection": "relu", TOP_K: None, ROUTER + "target_sparsity": 0.5, ROUTER + "zero_fallback": "argmax",
        BALANCE: 0.0, "routing.relu_l1.alpha": 1.2, "routing.relu_l1.lambda_init": 1e-8, "routing.relu_l1.lambda_max": 1.0}
CONDITIONS = [{TOP_K: 1, NORMALIZE: False}, {TOP_K: 4}, RELU, {EXPERTS: 2, HIDDEN: 1025}, {EXPERTS: 8, HIDDEN: 256}]
REFERENCES = {"vihsd": "exp-165", "vianli": "exp-166"}
FIRST = {"vihsd": 205, "vianli": 210}
SEEDS = {"vihsd": range(42, 57), "vianli": range(42, 72)}
CONFIGS = {f"{dataset}/exp-{FIRST[dataset] + i}": (dataset, changes)
           for dataset in FIRST for i, changes in enumerate(CONDITIONS)}


@lru_cache(None)
def flat(name):
    return flatten_hyperparameters(load_config(EXPERIMENTS / f"{name}.yaml"))


def lane_runs(folder):
    for path in sorted((ROOT / "configs/groups" / folder).glob("*.yaml")):
        group = load_config(path)
        for entry in group["runs"]:
            yield path.stem, group, entry, "/".join(Path(entry["config"]).with_suffix("").parts[-2:])


class TestConfigs(unittest.TestCase):
    def test_each_config_changes_only_the_intended_factor(self):
        for name, (dataset, changes) in CONFIGS.items():
            with self.subTest(name=name):
                new, old = flat(name), flat(f"{dataset}/{REFERENCES[dataset]}")
                different = {k: new.get(k) for k in new.keys() | old.keys() if new.get(k) != old.get(k)}
                self.assertEqual(different, {**changes, "experiment_id": name.split("/")[1]})


class TestLanes(unittest.TestCase):
    def test_lanes_cover_every_condition_and_seed_once(self):
        ids, seeds = [], defaultdict(list)
        for _, group, entry, name in lane_runs("d052"):
            self.assertIs(group["keep_checkpoints"], False)
            self.assertIs(group["evaluate_test"], True)
            ids.append(entry["run_id"])
            seeds[name].append(entry["seed"])
        self.assertEqual(sorted(ids), [f"run-{n}" for n in range(2000, 2225)])
        self.assertEqual({k: sorted(v) for k, v in seeds.items()},
                         {name: list(SEEDS[dataset]) for name, (dataset, _) in CONFIGS.items()})

    def test_all_conditions_of_a_seed_share_a_lane(self):
        lanes = defaultdict(set)
        for lane, _, entry, name in lane_runs("d052"):
            lanes[name.split("/")[0], entry["seed"]].add(lane)
        self.assertEqual(len(lanes), 45)
        self.assertEqual({len(v) for v in lanes.values()}, {1})

    def test_smoke_lanes_cover_every_config(self):
        self.assertEqual(sorted(name for *_, name in lane_runs("d052_smoke")), sorted(CONFIGS))


class TestComparisons(unittest.TestCase):
    def test_every_condition_has_one_primary_comparison_with_its_reference(self):
        primary = sorted((family, dataset, a, b) for family, main, _, dataset, a, b in COMPARISONS
                         if family.startswith("D052") and main)
        expected = sorted(("D052-A" if i < 3 else "D052-B", dataset, f"exp-{FIRST[dataset] + i}", REFERENCES[dataset])
                          for dataset in FIRST for i in range(5))
        self.assertEqual(primary, expected)


class TestParameters(unittest.TestCase):
    def test_expert_count_variants_match_reference_parameters(self):
        def parameters(experts, hidden):
            return sum(p.numel() for p in MoEHead(768, 3, num_experts=experts, top_k=2, expert_hidden_dim=hidden,
                                                  projection_scope="moe").parameters())

        reference = parameters(4, 512)
        self.assertEqual(parameters(2, 1025), reference)
        # E=8 không có H nguyên nào khớp đúng; H=256 lệch dưới 0,2%.
        self.assertLess(abs(parameters(8, 256) - reference) / reference, 0.002)


if __name__ == "__main__":
    unittest.main()
