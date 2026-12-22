"""Thống kê ghép cặp: đối chiếu scipy/sklearn, Holm, lọc run và bootstrap."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy import stats
from sklearn.metrics import f1_score

from scripts import analyze_paired as ap


def write_run(root, run_id, experiment, seed, score, labels=None, predictions=None, **change):
    folder = Path(root) / run_id
    (folder / "evaluation").mkdir(parents=True)
    manifest = {"run_id": run_id, "experiment_id": experiment, "seed": seed, "profile": "full", "status": "completed",
                "started_at": run_id, **change}
    (folder / "manifest.json").write_text(json.dumps(manifest))
    (folder / "summary.json").write_text(json.dumps({"validation": {"macro_f1": score}}))
    (folder / "evaluation/test.json").write_text(json.dumps({"macro_f1": score}))
    if labels is not None:
        items = [{"label": int(a), "prediction": int(b)} for a, b in zip(labels, predictions)]
        (folder / "evaluation/predictions.json").write_text(json.dumps({"predictions": items}))


class TestStatistics(unittest.TestCase):
    def test_paired_matches_scipy(self):
        d = np.random.default_rng(1).normal(0.2, 0.8, 20)
        result, reference = ap.paired(d, 1.0), stats.ttest_1samp(d, 0)
        self.assertAlmostEqual(result["p"], reference.pvalue)
        self.assertAlmostEqual(result["ci_low"], reference.confidence_interval().low)
        lower = stats.ttest_1samp(d, -1, alternative="greater").pvalue
        upper = stats.ttest_1samp(d, 1, alternative="less").pvalue
        self.assertAlmostEqual(result["p_tost"], max(lower, upper))

    def test_holm_known_values(self):
        np.testing.assert_allclose(ap.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])

    def test_weighted_f1_equals_sklearn_on_resampled_data(self):
        rng = np.random.default_rng(2)
        labels, predictions = rng.integers(0, 3, 60), rng.integers(0, 3, (2, 60))
        weights = rng.multinomial(60, np.full(60, 1 / 60), size=4)
        result = ap.weighted_macro_f1(labels, predictions, weights.astype(np.float32))
        for i, w in enumerate(weights):
            index = np.repeat(np.arange(60), w)
            for s in range(2):
                self.assertAlmostEqual(result[i, s], f1_score(labels[index], predictions[s][index], labels=[0, 1, 2],
                                                              average="macro", zero_division=0), places=5)


class TestRuns(unittest.TestCase):
    def test_filters_and_keeps_latest_duplicate(self):
        with tempfile.TemporaryDirectory() as root:
            write_run(root, "run-1", "exp-1", 42, 0.1)
            write_run(root, "run-2", "exp-1", 42, 0.2)
            write_run(root, "run-3", "exp-1", 43, 0.3, status="failed")
            write_run(root, "run-4", "exp-1", 44, 0.3, time_budget={"stopped_early": True})
            write_run(root, "run-5", "exp-1", 45, 0.3, profile="smoke")
            runs, skipped, duplicates = ap.load_runs([root])
        self.assertEqual({k: r["test"] for k, r in runs.items()}, {("exp-1", 42): 0.2})
        self.assertEqual(sorted(skipped), ["run-3", "run-4"])
        self.assertEqual(len(duplicates), 1)

    def test_bootstrap_interval_covers_clear_difference_and_holm_waits_for_all(self):
        rng = np.random.default_rng(3)
        labels = rng.integers(0, 3, 300)
        with tempfile.TemporaryDirectory() as root:
            for seed in range(4):
                bad = np.where(rng.random(300) < 0.5, rng.integers(0, 3, 300), labels)
                write_run(root, f"run-1{seed}", "exp-a", seed, 1.0, labels, labels)
                write_run(root, f"run-2{seed}", "exp-b", seed, f1_score(labels, bad, average="macro"), labels, bad)
            runs, _, _ = ap.load_runs([root])
            comparisons = [("F", True, "a-b", "x", "exp-a", "exp-b"), ("F", True, "thiếu", "x", "exp-a", "exp-c")]
            rows = ap.analyze(runs, bootstrap=300, comparisons=comparisons)
        self.assertGreater(rows[0]["boot_low"], 10)
        self.assertTrue(rows[0]["boot_low"] < rows[0]["mean"] < rows[0]["boot_high"])
        self.assertNotIn("p_holm", rows[0])
        self.assertIn("chưa đủ dữ liệu", ap.markdown(rows))


if __name__ == "__main__":
    unittest.main()
