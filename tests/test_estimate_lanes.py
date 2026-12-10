"""estimate_lanes.py phải cộng giờ theo từng lane, kể cả khi một experiment dùng ở nhiều lane (đợt nhiều seed D039)."""
import json
import tempfile
import unittest
from pathlib import Path

from scripts import estimate_lanes

ROOT = Path(__file__).resolve().parents[1]
MNLI = (ROOT / "configs/experiments/mnli/exp-172.yaml").as_posix()
SST2 = (ROOT / "configs/experiments/sst2/exp-176.yaml").as_posix()


def write_lane(directory, name, configs):
    runs = "".join(f"  - run_id: run-{900 + index}\n    config: {config}\n    seed: 42\n"
                   for index, config in enumerate(configs))
    (directory / f"{name}.yaml").write_text(f"evaluate_test: true\nruns:\n{runs}", encoding="utf-8")


def write_bench(runs_dir, experiment, speed, status="completed", index=[0]):
    index[0] += 1
    run = Path(runs_dir) / f"run-{index[0]}"
    run.mkdir(parents=True)
    (run / "manifest.json").write_text(json.dumps(dict(experiment_id=experiment, status=status)), encoding="utf-8")
    (run / "metrics.jsonl").write_text(json.dumps({"split": "train", "examples_per_second": speed}) + "\n", encoding="utf-8")


class EstimateLanesTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        group = self.root / "groups" / "tmp"
        group.mkdir(parents=True)
        write_lane(group, "x0", [MNLI, MNLI, SST2])
        write_lane(group, "x1", [MNLI, SST2, SST2, SST2])
        self.lanes = estimate_lanes.lane_entries("tmp", group_root=self.root / "groups")

    def test_shared_experiment_counted_in_every_lane(self):
        self.assertEqual([len(entries) for entries in self.lanes.values()], [3, 4])
        runs = self.root / "bench"
        write_bench(runs, "exp-172", 177)
        write_bench(runs, "exp-176", 245)
        speeds, failed = estimate_lanes.measured_speeds(runs, {"exp-172", "exp-176"})
        _, totals = estimate_lanes.estimate_lanes(self.lanes, speeds, failed)
        hours = {name: estimate_lanes.estimate_run(config, speeds[config["experiment_id"]])
                 for name, config in (("mnli", self.lanes["x0"][0][1]), ("sst2", self.lanes["x0"][2][1]))}
        self.assertAlmostEqual(totals["x0"], 2 * hours["mnli"] + hours["sst2"])
        self.assertAlmostEqual(totals["x1"], hours["mnli"] + 3 * hours["sst2"])

    def test_missing_or_failed_bench_marks_lane_unknown(self):
        runs = self.root / "bench"
        write_bench(runs, "exp-172", 177)
        write_bench(runs, "exp-176", 245, status="failed")
        speeds, failed = estimate_lanes.measured_speeds(runs, {"exp-172", "exp-176"})
        _, totals = estimate_lanes.estimate_lanes(self.lanes, speeds, failed)
        self.assertEqual(totals, {"x0": None, "x1": None})

    def test_speeds_are_averaged_per_experiment(self):
        runs = self.root / "bench"
        write_bench(runs, "exp-172", 170)
        write_bench(runs, "exp-172", 180)
        speeds, failed = estimate_lanes.measured_speeds(runs, {"exp-172"})
        self.assertEqual(speeds, {"exp-172": 175.0})
        self.assertFalse(failed)

    def test_experiment_lanes_mapping_still_available(self):
        mapping = estimate_lanes.experiment_lanes()
        self.assertEqual(mapping["exp-043"][0], "b0")


if __name__ == "__main__":
    unittest.main()
