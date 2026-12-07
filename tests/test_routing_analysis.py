"""Kiểm tra offline script phân tích routing trên encoder và dữ liệu nhỏ."""
import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from safetensors.torch import save_file
from torch.utils.data import DataLoader
from transformers import BertConfig
import yaml

from scripts import analyze_routing
from src.data.loader import DatasetBundle
from src.models.factory import build_model

LABELS = ["CLEAN", "OFFENSIVE", "HATE"]


class _Tokenizer:
    def decode(self, ids, skip_special_tokens=True):
        return " ".join(f"t{i}" for i in ids)


def _loader(n=13, batch_size=4):
    generator = torch.Generator().manual_seed(0)
    ids = torch.randint(1, 30, (n, 6), generator=generator)
    lengths = torch.randint(2, 7, (n,), generator=generator)
    mask = (torch.arange(6)[None] < lengths[:, None]).long()
    ids = ids * mask
    labels = torch.arange(n) % len(LABELS)
    rows = [{"input_ids": ids[i], "attention_mask": mask[i], "labels": labels[i]} for i in range(n)]
    return DataLoader(rows, batch_size=batch_size)


def _make_run(tmp, head):
    hf = BertConfig(vocab_size=30, hidden_size=8, intermediate_size=12, num_hidden_layers=1,
                    num_attention_heads=2, pad_token_id=0, max_position_embeddings=32).to_dict()
    config = {"seed": 42, "experiment_id": "exp-test", "dataset": {"id": "vihsd"},
              "model": {"backbone": "offline", "revision": None, "head": head},
              "training": {"mixed_precision": None}}
    run = Path(tmp) / "run-999"
    (run / "checkpoints").mkdir(parents=True)
    torch.manual_seed(0)
    model = build_model(config["model"], num_labels=3, hf_config=hf)
    save_file({k: v.contiguous() for k, v in model.state_dict().items()}, str(run / "checkpoints/best.safetensors"))
    (run / "resolved_config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    (run / "hf_config.json").write_text(json.dumps(hf), encoding="utf-8")
    (run / "labels.json").write_text(json.dumps({"label_names": LABELS}), encoding="utf-8")
    (run / "manifest.json").write_text(json.dumps({"status": "completed", "run_id": "run-999"}), encoding="utf-8")
    (run / "summary.json").write_text(json.dumps({"checkpoint": "checkpoints/best.safetensors", "best_epoch": 1}),
                                      encoding="utf-8")
    return run


MOE_HEAD = {"type": "moe", "pooling": "mean", "num_experts": 3, "expert_hidden_dim": 12, "dropout": 0.0,
            "router": {"scoring": "linear", "selection": "top_k", "top_k": 2}}


class TestRoutingAnalysis(unittest.TestCase):
    def test_summary_statistics_on_known_routing(self):
        arrays = {"labels": np.array([0, 0, 1, 1]), "predictions": np.array([0, 1, 1, 1]),
                  "confidence": np.array([.9, .6, .8, .7]), "lengths": np.array([3, 4, 5, 6]),
                  "probabilities": np.array([[.9, .1], [.8, .2], [.1, .9], [.2, .8]]),
                  "top_indices": np.array([[0], [0], [1], [1]]),
                  "routing_weights": np.ones((4, 1))}
        s = analyze_routing.summarize_routing(arrays, ["a", "b"])
        self.assertEqual(s["expert_by_class"]["counts"], [[2, 0], [0, 2]])
        self.assertAlmostEqual(s["association"]["nmi_top1_vs_label"], 1.0)
        self.assertAlmostEqual(s["association"]["cramers_v_top1_vs_label"], 1.0)
        self.assertEqual(s["load"]["fractions"], [.5, .5])
        self.assertAlmostEqual(s["classification"]["accuracy"], .75)

    def test_cli_writes_artifacts_matching_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = _make_run(tmp, MOE_HEAD)
            loader = _loader()
            bundle = DatasetBundle(_Tokenizer(), {"validation": loader, "test": loader}, LABELS,
                                   {i: i for i in range(3)}, 3, {})
            table = Path(tmp) / "table.csv"
            with patch.object(analyze_routing, "prepare_run_data", return_value=bundle):
                analyze_routing.main(["--run-dir", str(run), "--table", str(table)])
            out = run / "analysis/routing_validation"
            for name in ("summary.json", "per_example.csv", "expert_by_class.csv", "expert_by_class.png",
                         "expert_load.png", "routing_entropy.png", "length_by_expert.png"):
                self.assertTrue((out / name).is_file(), name)
            summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["num_examples"], 13)
            self.assertEqual(sum(map(sum, summary["expert_by_class"]["counts"])), 13)
            self.assertAlmostEqual(sum(summary["load"]["fractions"]), 1.0)
            self.assertEqual(summary["head_parameters"]["num_experts"], 3)
            # Đối chiếu với forward trực tiếp của model đã nạp.
            _, _, _, _, model = analyze_routing.load_run_model(run, torch.device("cpu"))
            batch = next(iter(loader))
            with torch.no_grad():
                _, aux = model(batch["input_ids"], batch["attention_mask"])
            with (out / "per_example.csv").open(encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 13)
            for i in range(len(batch["labels"])):
                self.assertEqual(int(rows[i]["choice_0_expert"]), int(aux["top_indices"][i, 0]))
                self.assertAlmostEqual(float(rows[i]["p_expert_1"]), float(aux["probabilities"][i, 1]), places=5)
                self.assertEqual(int(rows[i]["num_tokens"]), int(batch["attention_mask"][i].sum()))
            self.assertTrue(rows[0]["text"].startswith("t"))
            with table.open(encoding="utf-8") as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), 1)

    def test_relu_router_run_with_variable_active_experts(self):
        relu = {**MOE_HEAD, "num_experts": 4,
                "router": {"scoring": "linear", "selection": "relu", "target_sparsity": 0.5}}
        with tempfile.TemporaryDirectory() as tmp:
            run = _make_run(tmp, relu)
            loader = _loader()
            bundle = DatasetBundle(_Tokenizer(), {"validation": loader}, LABELS, {}, 3, {})
            table = Path(tmp) / "table.csv"
            with patch.object(analyze_routing, "prepare_run_data", return_value=bundle):
                analyze_routing.main(["--run-dir", str(run), "--table", str(table), "--no-text"])
            out = run / "analysis/routing_validation"
            summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["router_selection"], "relu")
            self.assertIsNone(summary["top_k"])
            hist = summary["active_experts"]["histogram"]
            self.assertEqual(sum(hist), 13)
            mean_active = sum(i * c for i, c in enumerate(hist)) / 13
            self.assertAlmostEqual(summary["active_experts"]["mean"], mean_active)
            self.assertAlmostEqual(summary["active_experts"]["zero_active_fraction"], hist[0] / 13)
            # Bảng expert × lớp chỉ gồm example có ít nhất một expert.
            self.assertEqual(sum(map(sum, summary["expert_by_class"]["counts"])), 13 - hist[0])
            params = summary["head_parameters"]
            self.assertEqual(params["router_selection"], "relu")
            self.assertGreater(params["active_per_example"], 0)
            _, _, _, _, model = analyze_routing.load_run_model(run, torch.device("cpu"))
            batch = next(iter(loader))
            with torch.no_grad():
                _, aux = model(batch["input_ids"], batch["attention_mask"])
            with (out / "per_example.csv").open(encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream))
            self.assertNotIn("choice_0_expert", rows[0])
            for i in range(len(batch["labels"])):
                self.assertEqual(int(rows[i]["num_active_experts"]), int(aux["active_mask"][i].sum()))
                self.assertAlmostEqual(float(rows[i]["gate_expert_2"]), float(aux["gates"][i, 2]), places=5)
            with table.open(encoding="utf-8") as stream:
                row = next(csv.DictReader(stream))
            self.assertEqual(row["router_selection"], "relu")

    def test_legacy_topk_arrays_without_dense_fields(self):
        arrays = {"labels": np.array([0, 1]), "predictions": np.array([0, 1]),
                  "confidence": np.array([.9, .8]), "lengths": np.array([3, 4]),
                  "probabilities": np.array([[.6, .3, .1], [.1, .2, .7]]),
                  "top_indices": np.array([[0, 1], [2, 1]]), "routing_weights": np.array([[2/3, 1/3], [.7/.9, .2/.9]])}
        s = analyze_routing.summarize_routing(arrays, ["a", "b"])
        self.assertEqual(s["top_k"], 2)
        self.assertEqual(s["active_experts"]["mean"], 2.0)
        self.assertEqual(s["expert_by_class"]["counts"], [[1, 0, 0], [0, 0, 1]])

    def test_single_expert_control_and_original_head(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = _make_run(tmp, {**MOE_HEAD, "num_experts": 1, "router": {**MOE_HEAD["router"], "top_k": 1}})
            bundle = DatasetBundle(_Tokenizer(), {"validation": _loader()}, LABELS, {}, 3, {})
            with patch.object(analyze_routing, "prepare_run_data", return_value=bundle):
                summary, out = analyze_routing.analyze_run(run, include_text=False)
            self.assertEqual(summary["load"]["fractions"], [1.0])
            self.assertFalse((out / "routing_entropy.png").exists())
        with tempfile.TemporaryDirectory() as tmp:
            run = _make_run(tmp, MOE_HEAD)
            config = yaml.safe_load((run / "resolved_config.yaml").read_text(encoding="utf-8"))
            config["model"]["head"] = {"type": "original"}
            (run / "resolved_config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
            with self.assertRaises(ValueError):
                analyze_routing.load_run_model(run, torch.device("cpu"))


if __name__ == "__main__":
    unittest.main()
