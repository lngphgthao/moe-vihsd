"""D028: mixed precision, scheduler, dynamic padding, MoE 2 giai đoạn, lane và tổng hợp kết quả."""
import contextlib
import csv
import io
import json
import os
from pathlib import Path
import re
import tempfile
import unittest
from unittest.mock import patch

import torch
from datasets import ClassLabel, Dataset, DatasetDict, Features, Value
from transformers import BertConfig, BertTokenizerFast
import yaml

from scripts import collect_runs, prepare_english_data, run_lanes
from scripts.run_group import run_group
from src.analysis.aggregate import (aggregate, collect_runs as collect_artifacts, latex_table,
                                    main as aggregate_main, markdown_table)
from src.data.loader import prepare_data
from src.models.factory import build_model, validate_model_config
from src.training import engine
from src.utils import load_config
from src.utils.artifacts import FIELDS

ROOT = Path(__file__).resolve().parents[1]
LANES = sorted((ROOT / "configs/groups/d028").glob("*.yaml"))


def tiny_model(head="moe"):
    hf = BertConfig(vocab_size=12, hidden_size=8, intermediate_size=12, num_hidden_layers=1,
                    num_attention_heads=2, num_labels=3).to_dict()
    head_config = {"type": "original"} if head == "original" else {
        "type": "moe", "pooling": "mean", "num_experts": 4, "expert_hidden_dim": 6, "dropout": 0.0,
        "router": {"scoring": "linear", "selection": "top_k", "top_k": 2}}
    return build_model({"backbone": "offline", "head": head_config}, 3, hf_config=hf)


def tiny_loader():
    data = Dataset.from_dict({"input_ids": [[2, 3, 0], [2, 4, 5]] * 2,
                              "attention_mask": [[1, 1, 0], [1, 1, 1]] * 2,
                              "labels": [0, 1, 2, 0]}).with_format("torch")
    return torch.utils.data.DataLoader(data, batch_size=2)


class TestEngine(unittest.TestCase):
    def test_linear_scheduler_warms_up_then_decays_to_zero(self):
        parameter = torch.nn.Parameter(torch.zeros(1))
        optimizer = torch.optim.SGD([parameter], lr=1.0)
        scheduler = engine.create_scheduler(optimizer, {"lr_scheduler": "linear", "warmup_ratio": 0.2}, 10)
        rates = []
        for _ in range(10):
            rates.append(optimizer.param_groups[0]["lr"])
            optimizer.step()
            scheduler.step()
        self.assertEqual(rates[:3], [0.0, 0.5, 1.0])
        self.assertAlmostEqual(rates[-1], 1 / 8)
        self.assertEqual(optimizer.param_groups[0]["lr"], 0.0)
        self.assertIsNone(engine.create_scheduler(optimizer, {"lr_scheduler": None}, 10))
        with self.assertRaises(ValueError):
            engine.create_scheduler(optimizer, {"lr_scheduler": "cosine"}, 10)

    def test_fp16_falls_back_on_cpu_and_rejects_unknown(self):
        cpu = torch.device("cpu")
        self.assertIsNone(engine.resolve_precision({"mixed_precision": "fp16"}, cpu))
        self.assertIsNone(engine.resolve_precision({}, cpu))
        self.assertEqual(engine.resolve_precision({"mixed_precision": "bf16"}, cpu), "bf16")
        with self.assertRaises(ValueError):
            engine.resolve_precision({"mixed_precision": "fp8"}, cpu)

    def test_overflow_step_is_skipped_with_scaler_and_raises_without(self):
        config = {"training": {"loss_type": "cross_entropy"}}
        for use_scaler in (True, False):
            with self.subTest(use_scaler=use_scaler):
                torch.manual_seed(0)
                model = tiny_model()
                optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
                calls = []
                target = model.head.classifier.weight

                def poison(grad):
                    calls.append(1)
                    return torch.full_like(grad, float("inf")) if len(calls) == 1 else grad

                target.register_hook(poison)
                before = target.detach().clone()
                if use_scaler:
                    scaler = torch.amp.GradScaler("cpu")
                    metrics = engine.train_epoch(model, tiny_loader(), optimizer, torch.device("cpu"), 0.0,
                                                 1, 1, config, ["a", "b", "c"], scaler=scaler)
                    self.assertEqual(metrics["skipped_steps"], 1)
                    self.assertTrue(torch.isfinite(target).all())
                    self.assertFalse(torch.equal(before, target.detach()))
                else:
                    with self.assertRaisesRegex(ValueError, "Non-finite gradient norm"):
                        engine.train_epoch(model, tiny_loader(), optimizer, torch.device("cpu"), 0.0,
                                           1, 1, config, ["a", "b", "c"])


class TestDynamicPadding(unittest.TestCase):
    def tokenizer(self, directory):
        vocab = Path(directory) / "vocab.txt"
        vocab.write_text("\n".join(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "a", "b", "c", "d"]), encoding="utf-8")
        return BertTokenizerFast(vocab_file=str(vocab))

    def test_batches_pad_to_longest_and_match_static_tokens(self):
        features = Features({"premise": Value("string"), "hypothesis": Value("string"),
                             "label": ClassLabel(names=["x", "y"])})
        split = Dataset.from_dict({"premise": ["a", "a b c d"], "hypothesis": ["b", "c"], "label": [0, 1]},
                                  features=features)
        raw = DatasetDict(train=split, validation=split, test=split)
        config = {"input_mode": "nli", "name": "offline", "tokenizer": "offline", "premise_column": "premise",
                  "hypothesis_column": "hypothesis", "label_column": "label", "max_length": 16,
                  "train_split": "train", "validation_split": "validation", "test_split": "test",
                  "batch_size": 1, "num_workers": 0}
        with tempfile.TemporaryDirectory() as directory:
            tokenizer = self.tokenizer(directory)
            with patch("src.data.loader._load_raw", return_value=raw), \
                 patch("src.data.loader.AutoTokenizer.from_pretrained", return_value=tokenizer):
                static = prepare_data(config)
                dynamic = prepare_data({**config, "dynamic_padding": True, "batch_size": 2})
        static_rows = list(static.loaders["validation"])
        batch = next(iter(dynamic.loaders["validation"]))
        self.assertEqual(batch["input_ids"].shape, (2, 8))
        self.assertEqual(static_rows[0]["input_ids"].shape, (1, 16))
        for index, row in enumerate(static_rows):
            length = int(batch["attention_mask"][index].sum())
            self.assertEqual(batch["input_ids"][index, :length].tolist(), row["input_ids"][0, :length].tolist())
        self.assertEqual(batch["labels"].tolist(), [0, 1])


class TestTwoStageGroup(unittest.TestCase):
    def write_group(self, root, entries):
        path = root / "group.yaml"
        path.write_text(yaml.safe_dump({"evaluate_test": True, "runs": entries}), encoding="utf-8")
        return path

    def entries(self):
        configs = ROOT / "configs/experiments/sst2"
        return [{"run_id": "run-900", "name": "stage1", "config": str(configs / "exp-048.yaml"), "seed": 42},
                {"run_id": "run-901", "init_from": "stage1", "config": str(configs / "exp-049.yaml"), "seed": 42}]

    def fake_train(self, run_root, fail=()):
        calls = []

        def train(argv):
            calls.append(argv)
            run_id = argv[argv.index("--run-id") + 1]
            if run_id in fail:
                raise RuntimeError(f"boom {run_id}")
            config = load_config(argv[argv.index("--config") + 1])
            path = run_root / run_id
            (path / "checkpoints").mkdir(parents=True)
            (path / "checkpoints/best.safetensors").write_bytes(b"x")
            (path / "manifest.json").write_text(json.dumps({"status": "completed",
                                                            "experiment_id": config["experiment_id"]}))
            (path / "summary.json").write_text(json.dumps({"checkpoint": "checkpoints/best.safetensors"}))
            (path / "resolved_config.yaml").write_text(yaml.safe_dump({"profile": "full"}))
            return path
        return train, calls

    def test_stage_two_receives_stage_one_checkpoint_and_test_runs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train, calls = self.fake_train(root / "runs")
            with patch.dict(os.environ, {"RUNS_DIR": str(root / "runs")}), patch("train.main", side_effect=train), \
                 patch("evaluate.evaluate_run", return_value={"macro_f1": .5, "accuracy": .6, "weighted_f1": .7}) as ev:
                run_group(self.write_group(root, self.entries()), False, tracker=root / "tracker.csv")
            expected = (root / "runs/run-900/checkpoints/best.safetensors").resolve().as_posix()
            self.assertIn(f"training.initial_checkpoint={expected}", calls[1])
            self.assertFalse(any("initial_checkpoint" in part for part in calls[0]))
            self.assertEqual(ev.call_count, 2)
            rows = {r["run_id"]: r for r in csv.DictReader((root / "tracker.csv").read_text(encoding="utf-8").splitlines())}
            self.assertEqual(rows["run-901"]["test_macro_f1"], "0.5")

    def test_failed_stage_one_skips_dependent_and_reports(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train, calls = self.fake_train(root / "runs", fail={"run-900"})
            with patch.dict(os.environ, {"RUNS_DIR": str(root / "runs")}), patch("train.main", side_effect=train):
                with self.assertRaisesRegex(SystemExit, "run-901.*skipped"):
                    run_group(self.write_group(root, self.entries()), False, tracker=root / "tracker.csv",
                              evaluate_test=False, continue_on_error=True)
            self.assertEqual(len(calls), 1)

    def test_init_from_must_reference_earlier_entry(self):
        with tempfile.TemporaryDirectory() as directory:
            entries = list(reversed(self.entries()))
            with self.assertRaisesRegex(ValueError, "earlier entry"):
                run_group(self.write_group(Path(directory), entries), False, tracker=Path(directory) / "t.csv")


class TestLanes(unittest.TestCase):
    def test_lanes_have_disjoint_ids_valid_configs_and_fixed_moe_design(self):
        self.assertEqual([path.stem for path in LANES], ["a0", "a1", "b0", "b1", "c0", "c1", "d0", "d1"])
        run_ids, experiments = [], []
        for lane in LANES:
            group = load_config(lane)
            start = None
            for entry in group["runs"]:
                number = int(re.fullmatch(r"run-(\d+)", entry["run_id"]).group(1))
                start = number if start is None else start
                self.assertTrue(start <= number < start + 10, entry["run_id"])
                run_ids.append(entry["run_id"])
                config = load_config((lane.parent / entry["config"]).resolve())
                experiments.append(config["experiment_id"])
                validate_model_config(config["model"])
                self.assertTrue(group["evaluate_test"])
                if config["model"]["head"]["type"] == "moe":
                    head = config["model"]["head"]
                    self.assertEqual((head["num_experts"], head["router"]["top_k"]), (4, 2))
                if entry.get("init_from"):
                    self.assertFalse(config["model"]["freeze_backbone"])
                    self.assertIsNone(config["training"]["initial_checkpoint"])
                if config["dataset"]["id"] in {"mnli", "anli", "sst2"}:
                    self.assertEqual(config["training"]["mixed_precision"], "fp16")
                    self.assertTrue(config["dataset"]["dynamic_padding"])
        self.assertEqual(len(run_ids), len(set(run_ids)))
        self.assertEqual(len(experiments), len(set(experiments)))
        self.assertEqual(len(experiments), 15)

    def test_new_experiment_ids_do_not_reuse_existing_configs(self):
        seen = {}
        for path in (ROOT / "configs/experiments").rglob("exp-*.yaml"):
            self.assertNotIn(path.stem, seen, f"{path} duplicates {seen.get(path.stem)}")
            seen[path.stem] = path

    def test_account_lanes_and_commands(self):
        self.assertEqual(run_lanes.account_lanes("b"), ["b0", "b1"])
        self.assertEqual(run_lanes.lane_datasets(["d1"]), ["vianli", "vihsd"])
        self.assertIn("--auto-run-ids", run_lanes.lane_command("a0", "smoke"))
        self.assertIn("--continue-on-error", run_lanes.lane_command("a0", "full"))
        bench = run_lanes.lane_command("a0", "bench")
        self.assertIn("--smoke-test", bench)
        self.assertIn("--no-evaluate-test", bench)
        self.assertIn(f"training.smoke.max_train_samples={run_lanes.BENCH_TRAIN_SAMPLES}", bench)

    def test_missing_model_access_stops_before_any_lane_starts(self):
        with tempfile.TemporaryDirectory() as directory, \
                patch.dict(os.environ, {"RUNS_DIR": str(Path(directory) / "runs")}), \
                patch("huggingface_hub.snapshot_download", side_effect=PermissionError("gated")) as download, \
                patch("scripts.run_lanes.subprocess.run") as run:
            with self.assertRaisesRegex(PermissionError, "gated"):
                run_lanes.main(["--lanes", "d1", "--mode", "full", "--gpus", "1"])
            run.assert_not_called()
            download.side_effect = None
            run.return_value.returncode = 0
            with patch("scripts.run_lanes.prepare_data"):
                self.assertEqual(run_lanes.main(["--lanes", "d1", "--mode", "full", "--gpus", "1"]), 0)
            self.assertEqual(download.call_args.args[0], "vinai/phobert-base")
            self.assertEqual(run.call_args.kwargs["env"]["HF_HUB_OFFLINE"], "1")

    def test_d029_sweep_lanes_change_only_learning_rates(self):
        sweep = sorted((ROOT / "configs/groups/d029").glob("*.yaml"))
        self.assertEqual([path.stem for path in sweep], ["a0", "a1", "b0", "b1"])
        self.assertEqual(run_lanes.account_lanes("a", "d029"), ["a0", "a1"])
        self.assertIn(str(ROOT / "configs/groups/d029/b1.yaml"), run_lanes.lane_command("b1", "full", "d029"))
        with self.assertRaises(ValueError):
            run_lanes.lane_dir("missing")
        d028_ids = {entry["run_id"] for lane in LANES for entry in load_config(lane)["runs"]}
        lr_keys = {"head_learning_rate", "router_learning_rate", "learning_rate", "epochs", "initial_checkpoint"}
        run_ids = []
        for lane in sweep:
            group = load_config(lane)
            self.assertTrue(group["evaluate_test"])
            for entry in group["runs"]:
                run_ids.append(entry["run_id"])
                path = (lane.parent / entry["config"]).resolve()
                config = load_config(path)
                base = load_config((path.parent / yaml.safe_load(path.read_text(encoding="utf-8"))["base_config"]).resolve())
                # Sweep giữ nguyên dữ liệu, backbone, kiến trúc head; chỉ LR (và recipe stage 2) đổi.
                self.assertEqual(config["dataset"], base["dataset"])
                self.assertEqual(config["model"]["head"], base["model"]["head"])
                changed = {key for key in config["training"] if config["training"][key] != base["training"].get(key)}
                self.assertTrue(changed <= lr_keys, changed)
                if entry.get("init_from"):
                    self.assertFalse(config["model"]["freeze_backbone"])
        self.assertEqual(len(run_ids), len(set(run_ids)))
        self.assertFalse(set(run_ids) & d028_ids)

    def test_d030_lanes_change_only_epochs_lr_or_balance(self):
        lanes = sorted((ROOT / "configs/groups/d030").glob("*.yaml"))
        self.assertEqual([path.stem for path in lanes], ["a0", "a1", "b0", "b1"])
        earlier = {entry["run_id"] for group_set in ("d028", "d029")
                   for lane in (ROOT / "configs/groups" / group_set).glob("*.yaml")
                   for entry in load_config(lane)["runs"]}
        allowed = {"head_learning_rate", "router_learning_rate", "learning_rate", "epochs", "initial_checkpoint"}
        run_ids, coefs = [], {}
        for lane in lanes:
            group = load_config(lane)
            self.assertTrue(group["evaluate_test"])
            for entry in group["runs"]:
                run_ids.append(entry["run_id"])
                path = (lane.parent / entry["config"]).resolve()
                config = load_config(path)
                base = load_config((path.parent / yaml.safe_load(path.read_text(encoding="utf-8"))["base_config"]).resolve())
                self.assertEqual(config["dataset"], base["dataset"])
                self.assertEqual(config["model"]["head"], base["model"]["head"])
                changed = {key for key in config["training"] if config["training"][key] != base["training"].get(key)}
                self.assertTrue(changed <= allowed, changed)
                coef = config["routing"]["balance_loss_coef"]
                if entry.get("init_from"):
                    # Stage 2 giữ coef của stage 1 và mở encoder.
                    self.assertFalse(config["model"]["freeze_backbone"])
                    self.assertEqual(coef, coefs[entry["init_from"]])
                else:
                    self.assertTrue(config["model"]["freeze_backbone"])
                if entry.get("name"):
                    coefs[entry["name"]] = coef
        self.assertEqual(sorted(coefs.values()), [0.1, 0.1, 0.5, 0.5])
        self.assertEqual(len(run_ids), len(set(run_ids)))
        self.assertFalse(set(run_ids) & earlier)

    def test_estimate_scales_bench_speed_to_full_budget(self):
        from scripts import estimate_lanes
        config = load_config(ROOT / "configs/experiments/mnli/exp-041.yaml")
        hours = estimate_lanes.estimate_run(config, 100.0)
        train = 3 * 382702 / 100
        evaluations = -(-3 * -(-382702 // 32) // 4000)
        self.assertAlmostEqual(hours, (train + evaluations * 10000 / 200) / 3600)
        mapping = estimate_lanes.experiment_lanes()
        self.assertEqual(mapping["exp-043"][0], "b0")
        self.assertEqual(mapping["exp-055"][0], "d1")

    def test_notebook_compiles_and_uses_lane_runner(self):
        notebook = json.loads((ROOT / "notebooks/d028_kaggle_lanes.ipynb").read_text(encoding="utf-8"))
        source = []
        for cell in notebook["cells"]:
            if cell["cell_type"] != "code":
                continue
            self.assertEqual(cell["outputs"], [])
            text = "".join(cell["source"])
            source.append(text)
            compile("\n".join(line[:len(line) - len(line.lstrip())] + "pass" if line.lstrip().startswith("!")
                              else line for line in text.splitlines()), "notebook", "exec")
        joined = "\n".join(source)
        self.assertIn("scripts/run_lanes.py {TARGET} --mode {RUN_MODE}", joined)
        self.assertIn("LANES = None", joined)
        self.assertIn("scripts/estimate_lanes.py", joined)
        self.assertTrue((ROOT / "scripts/estimate_lanes.py").is_file())


class TestPreparedData(unittest.TestCase):
    def test_content_hash_is_order_and_value_sensitive(self):
        split = Dataset.from_dict({"sentence": ["a", "b"], "label": [0, 1]})
        same = prepare_english_data.content_sha256(split, ["sentence", "label"])
        self.assertEqual(same, prepare_english_data.content_sha256(split, ["sentence", "label"]))
        changed = Dataset.from_dict({"sentence": ["a", "c"], "label": [0, 1]})
        self.assertNotEqual(same, prepare_english_data.content_sha256(changed, ["sentence", "label"]))
        with self.assertRaises(ValueError):
            prepare_english_data.verify({"splits": {"train": 2}, "content_sha256": {}, "labels": []},
                                        {"splits": {"train": 3}, "content_sha256": {}, "labels": []})

    def test_committed_manifests_match_base_config_sizes(self):
        for name in ("mnli", "anli", "sst2"):
            manifest = yaml.safe_load((ROOT / f"data/manifests/{name}.yaml").read_text(encoding="utf-8"))
            dataset = load_config(ROOT / f"configs/base/{name}.yaml")["dataset"]
            self.assertEqual(manifest["splits"], dataset["expected_split_sizes"])
            self.assertEqual(manifest["labels"], dataset["label_names"])


class TestResults(unittest.TestCase):
    def make_run(self, root, run_id, *, profile="full", freeze=False, init=None, val=.8, test=.7):
        path = root / run_id
        path.mkdir(parents=True)
        manifest = {"run_id": run_id, "experiment_id": "exp-041", "seed": 42, "status": "completed",
                    "profile": profile, "verification": "unverified", "config_fingerprint": "f",
                    "dataset": {"id": "mnli"}, "model": {"backbone": "b", "freeze_backbone": freeze,
                                                         "head": {"type": "moe"}},
                    "started_at": run_id}
        if init:
            manifest["initial_checkpoint"] = init
            (path / "resolved_config.yaml").write_text(yaml.safe_dump(
                {"dataset": {}, "model": {}, "routing": {}, "training": {"initial_checkpoint": init}}))
        (path / "manifest.json").write_text(json.dumps(manifest))
        (path / "summary.json").write_text(json.dumps({"validation": {"macro_f1": val}, "best_epoch": 1}))
        (path / "evaluation").mkdir()
        (path / "evaluation/test.json").write_text(json.dumps({"macro_f1": test, "per_class_f1": {"x": .5}}))
        (path / "checkpoints").mkdir()
        (path / "checkpoints/best.safetensors").write_bytes(b"x")
        return path

    def test_regime_gap_and_tables(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.make_run(root, "run-100", init="ckpt")
            rows = collect_artifacts(root)
            self.assertEqual(rows[0]["regime"], "two_stage")
            self.assertAlmostEqual(rows[0]["val_test_gap_macro_f1"], .1)
            self.assertEqual(rows[0]["test_f1_x"], .5)
            grouped = aggregate(rows)
            self.assertIn("| mnli | exp-041 | moe | two_stage | 1 | 0.8000 | 0.7000 | 0.1000 |", markdown_table(grouped))
            self.assertIn(r"two\_stage", latex_table(grouped))

    def test_two_stage_seeds_group_despite_different_checkpoint_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for seed in (42, 43):
                path = self.make_run(root, f"run-{seed}", init=f"/runs/stage1-{seed}/best.safetensors")
                manifest = json.loads((path / "manifest.json").read_text())
                manifest.update(seed=seed, config_fingerprint=f"hash-{seed}")
                (path / "manifest.json").write_text(json.dumps(manifest))
            grouped = aggregate(collect_artifacts(root))
            self.assertEqual([(row["seeds"], row["validation_n"]) for row in grouped], [("42,43", 2)])

    def test_duplicate_seed_is_listed_and_can_be_excluded(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.make_run(root / "runs", "run-100", val=.1)
            self.make_run(root / "runs", "run-101", val=.8)
            argv = ["--runs-dir", str(root / "runs"), "--output-dir", str(root / "out")]
            with self.assertRaisesRegex(ValueError, "run-100, run-101"):
                aggregate_main(argv)
            aggregate_main([*argv, "--exclude", "run-100"])
            summary = list(csv.DictReader((root / "out/summary.csv").read_text(encoding="utf-8").splitlines()))
            self.assertEqual([row["validation_mean_macro_f1"] for row in summary], ["0.8"])
            runs = list(csv.DictReader((root / "out/runs.csv").read_text(encoding="utf-8").splitlines()))
            self.assertEqual([(row["run_id"], row["excluded"]) for row in runs], [("run-100", "True"), ("run-101", "")])
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                aggregate_main([*argv, "--exclude", "run-999"])

    def test_merge_tracker_keeps_finished_rows_and_fills_blanks(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            base = {**dict.fromkeys(FIELDS, ""), "run_id": "run-100", "experiment_id": "exp-041", "profile": "full"}
            current = {**base, "status": "final", "verification": "verified", "val_macro_f1": "0.9"}
            incoming = {**base, "status": "failed", "verification": "unverified", "val_macro_f1": "0.1",
                        "test_macro_f1": "0.7"}
            planned = {**base, "run_id": "run-101", "status": "planned"}
            done = {**planned, "status": "completed", "val_macro_f1": "0.8"}
            for name, rows in (("tracker.csv", [current, planned]), ("source.csv", [incoming, done])):
                with (root / name).open("w", newline="", encoding="utf-8") as stream:
                    writer = csv.DictWriter(stream, fieldnames=FIELDS)
                    writer.writeheader()
                    writer.writerows(rows)
            collect_runs.merge_tracker([root / "source.csv"], root / "tracker.csv")
            rows = list(csv.DictReader((root / "tracker.csv").read_text(encoding="utf-8").splitlines()))
            self.assertEqual(rows, [{**current, "test_macro_f1": "0.7"}, done])

    def test_collect_copies_full_runs_merges_tracker_and_detects_collisions(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "kaggle-a"
            self.make_run(source / "runs", "run-100")
            self.make_run(source / "runs_smoke", "run-180", profile="smoke")
            row = dict.fromkeys(FIELDS, "")
            row.update(run_id="run-100", experiment_id="exp-041", status="completed", profile="full",
                       val_macro_f1="0.8")
            smoke = {**row, "run_id": "run-180", "profile": "smoke"}
            with (source / "experiment_tracker.csv").open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=FIELDS)
                writer.writeheader()
                writer.writerows([row, smoke])
            tracker = root / "tracker.csv"
            dest = root / "runs"
            for _ in range(2):  # chạy lại là idempotent
                collect_runs.main(["--source", str(source), "--dest", str(dest), "--tracker", str(tracker)])
            self.assertTrue((dest / "run-100/manifest.json").exists())
            self.assertFalse((dest / "run-100/checkpoints/best.safetensors").exists())
            self.assertFalse((dest / "run-180").exists())
            rows = list(csv.DictReader(tracker.read_text(encoding="utf-8").splitlines()))
            self.assertEqual([r["run_id"] for r in rows], ["run-100"])
            other = root / "kaggle-b"
            self.make_run(other, "run-100", val=.1)
            manifest = json.loads((other / "run-100/manifest.json").read_text())
            manifest["config_fingerprint"] = "different"
            (other / "run-100/manifest.json").write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "collision"):
                collect_runs.main(["--source", str(other), "--dest", str(dest), "--tracker", str(tracker)])


if __name__ == "__main__":
    unittest.main()
