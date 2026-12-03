"""Ước lượng giờ chạy full của từng lane D028 từ output ``run_lanes.py --mode bench``.

Usage:
    python scripts/estimate_lanes.py --runs-dir /kaggle/working/runs_bench [--group-set d029]

Mỗi run bench train một epoch trên vài nghìn mẫu với batch/precision/padding của full,
nên ``examples_per_second`` trong metrics.jsonl gần với tốc độ thật (gồm cả warm-up CUDA,
do đó ước lượng thiên về chậm). Giờ full ước lượng =
    epochs × số mẫu train / tốc độ train  +  số lần validation × số mẫu val / tốc độ eval,
với tốc độ eval xấp xỉ 2× tốc độ train (forward-only). Đây là ước lượng thô để quyết định
chia lane trước khi chạy, không phải phép đo chi phí để báo cáo.
"""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.utils import load_config

GROUP_ROOT = ROOT / "configs/groups"
EVAL_SPEEDUP = 2.0


def experiment_lanes(group_set="d028"):
    mapping = {}
    for path in sorted((GROUP_ROOT / group_set).glob("*.yaml")):
        for entry in load_config(path)["runs"]:
            config = load_config((path.parent / entry["config"]).resolve())
            mapping[config["experiment_id"]] = (path.stem, config)
    return mapping


def estimate_run(config, examples_per_second):
    training, dataset = config["training"], config["dataset"]
    sizes = dataset["expected_split_sizes"]
    train_n, val_n = sizes[dataset["train_split"]], sizes[dataset["validation_split"]]
    epochs = int(training["epochs"])
    steps = epochs * -(-train_n // int(training["batch_size"]))
    frequency = training.get("eval_frequency")
    evaluations = -(-steps // frequency) if frequency else epochs
    seconds = epochs * train_n / examples_per_second
    seconds += evaluations * val_n / (EVAL_SPEEDUP * examples_per_second)
    return seconds / 3600


def main(argv=None):
    parser = argparse.ArgumentParser(description="Estimate full-lane hours from bench runs.")
    parser.add_argument("--runs-dir", required=True)
    parser.add_argument("--budget-hours", type=float, default=11.5)
    parser.add_argument("--group-set", default="d028")
    args = parser.parse_args(argv)
    lanes = experiment_lanes(args.group_set)
    totals, rows = {}, []
    for manifest_path in sorted(Path(args.runs_dir).glob("run-*/manifest.json")):
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        experiment = manifest["experiment_id"]
        if experiment not in lanes:
            continue
        lane, config = lanes[experiment]
        metrics = manifest_path.parent / "metrics.jsonl"
        speeds = [json.loads(line).get("examples_per_second") for line in
                  (metrics.read_text(encoding="utf-8").splitlines() if metrics.exists() else [])
                  if '"split": "train"' in line]
        speeds = [speed for speed in speeds if speed]
        if manifest.get("status") != "completed" or not speeds:
            rows.append(f"| {lane} | {experiment} | {manifest.get('status')} | — | — |")
            totals.setdefault(lane, None)
            continue
        hours = estimate_run(config, speeds[-1])
        rows.append(f"| {lane} | {experiment} | completed | {speeds[-1]:.0f} | {hours:.1f} |")
        if lane not in totals or totals[lane] is not None:
            totals[lane] = (totals.get(lane) or 0.0) + hours
    print("| Lane | Experiment | Bench | Train ex/s | Full h (ước lượng) |\n|---|---|---|---:|---:|")
    print("\n".join(rows))
    print()
    for lane, hours in sorted(totals.items()):
        if hours is None:
            verdict = "THIẾU SỐ ĐO: có run bench lỗi, xem console.log"
        elif hours > args.budget_hours:
            verdict = f"VƯỢT budget {args.budget_hours} h: giảm epoch hoặc chia lane trước khi full"
        else:
            verdict = "ok"
        print(f"lane {lane}: {'—' if hours is None else f'{hours:.1f} h'} -> {verdict}")


if __name__ == "__main__":
    main()
