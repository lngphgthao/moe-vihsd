"""Overlap train–test, loại mẫu test và thước đo hành vi expert."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from sklearn.metrics import f1_score, normalized_mutual_info_score

from scripts import analyze_paired as ap
from scripts.analyze_experts import routing_metrics
from scripts.find_test_overlap import overlap


def record(counts, examples, entropy):
    return {"assignment_counts": counts, "example_count": examples, "routing_entropy": entropy}


class TestOverlap(unittest.TestCase):
    def test_normalization(self):
        train = [{"t": "Xin_chào  Bạn"}, {"t": "khác"}]
        self.assertEqual(overlap(train, [{"t": "xin chào bạn"}, {"t": "mới"}, {"t": "Kha\u0301c"}], ["t"]), [0, 2])

    def test_excluded_examples_do_not_count(self):
        labels, guesses = [0, 1, 2, 0, 1, 2], [0, 1, 1, 1, 1, 2]
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root)
            (folder / "evaluation").mkdir()
            (folder / "evaluation/predictions.json").write_text(json.dumps(
                {"predictions": [{"label": a, "prediction": b} for a, b in zip(labels, guesses)]}))
            runs = {("exp-1", 42): {"run_id": "run-1", "folder": folder, "test": 0.0}}
            result = ap.exclude_examples(runs, {"exp-1"}, {"labels": labels, "indices": [3]})
            with self.assertRaises(ValueError):
                ap.exclude_examples(runs, {"exp-1"}, {"labels": labels[::-1], "indices": []})
        expected = f1_score(np.delete(labels, 3), np.delete(guesses, 3), average="macro")
        self.assertAlmostEqual(result["exp-1", 42]["test"], expected, places=6)


class TestRoutingMetrics(unittest.TestCase):
    def test_uniform_and_specialized(self):
        uniform = routing_metrics({"a": record([50, 50], 100, np.log(2)), "b": record([50, 50], 100, np.log(2))})
        self.assertAlmostEqual(uniform["load_cv"], 0)
        self.assertAlmostEqual(uniform["entropy_normalized"], 1)
        self.assertAlmostEqual(uniform["nmi"], 0)
        special = routing_metrics({"a": record([100, 0], 100, 0.0), "b": record([0, 100], 100, 0.0)})
        self.assertAlmostEqual(special["nmi"], 1)

    def test_nmi_matches_sklearn(self):
        table = np.array([[30, 10, 5], [8, 22, 15]])
        classes = np.repeat([0, 1], table.sum(1))
        experts = np.concatenate([np.repeat(range(3), row) for row in table])
        result = routing_metrics({str(i): record(list(map(int, row)), int(row.sum()), 1.0) for i, row in enumerate(table)})
        expected = normalized_mutual_info_score(classes, experts, average_method="geometric")
        self.assertAlmostEqual(result["nmi"], expected)
        self.assertLess(result["nmi_corrected"], result["nmi"])


if __name__ == "__main__":
    unittest.main()
