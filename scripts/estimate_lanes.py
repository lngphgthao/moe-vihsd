"""Ước lượng giờ chạy full của từng lane D028 từ output ``run_lanes.py --mode bench``.

Usage:
    python scripts/estimate_lanes.py --runs-dir /kaggle/working/runs_bench [--group-set d029] [--lanes a0 a1]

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


def lane_entries(group_set="d028", group_root=GROUP_ROOT):
    """Các run của từng lane theo đúng định nghĩa lane: {lane: [(run_id, config), ...]}.

    Khác experiment_lanes: một experiment dùng ở nhiều lane (đợt nhiều seed) vẫn được tính cho
    từng lane, thay vì chỉ gán cho lane cuối."""
    lanes = {}
    for path in sorted((Path(group_root) / group_set).glob("*.yaml")):
        entries = []
        for entry in load_config(path)["runs"]:
            config = load_config((path.parent / entry["config"]).resolve())
            entries.append((entry.get("run_id"), config))
        lanes[path.stem] = entries
    return lanes


def measured_speeds(runs_dir, experiments):
    """Tốc độ train bench trung bình theo experiment; experiment có run bench lỗi/thiếu số đo bị loại."""
    speeds, failed = {}, set()
    for manifest_path in sorted(Path(runs_dir).glob("run-*/manifest.json")):
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        experiment = manifest["experiment_id"]
        if experiment not in experiments:
            continue
        metrics = manifest_path.parent / "metrics.jsonl"
        values = [json.loads(line).get("examples_per_second") for line in
                  (metrics.read_text(encoding="utf-8").splitlines() if metrics.exists() else [])
                  if '"split": "train"' in line]
        values = [value for value in values if value]
        if manifest.get("status") != "completed" or not values:
            failed.add(experiment)
            continue
        speeds.setdefault(experiment, []).append(values[-1])
    return {experiment: sum(values) / len(values) for experiment, values in speeds.items()}, failed


def estimate_lanes(lanes, speeds, failed):
    """(dòng bảng, tổng giờ theo lane). Tổng là None nếu lane có experiment thiếu số đo."""
    rows, totals = [], {}
    for lane, entries in lanes.items():
        total = 0.0
        for run_id, config in entries:
            experiment = config["experiment_id"]
            if experiment in speeds and experiment not in failed:
                hours = estimate_run(config, speeds[experiment])
                rows.append(f"| {lane} | {run_id or 'auto'} | {experiment} | {speeds[experiment]:.0f} | {hours:.1f} |")
                total = None if total is None else total + hours
            else:
                rows.append(f"| {lane} | {run_id or 'auto'} | {experiment} | — | — |")
                total = None
        totals[lane] = total
    return rows, totals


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
    parser.add_argument("--lanes", nargs="+", default=None,
                        help="Chỉ ước lượng các lane này (ví dụ a0 a1 cho tài khoản A); mặc định là mọi lane của group set")
    args = parser.parse_args(argv)
    lanes = lane_entries(args.group_set)
    if args.lanes:
        lanes = {lane: lanes[lane] for lane in args.lanes}
    experiments = {config["experiment_id"] for entries in lanes.values() for _, config in entries}
    speeds, failed = measured_speeds(args.runs_dir, experiments)
    rows, totals = estimate_lanes(lanes, speeds, failed)
    print("| Lane | Run | Experiment | Train ex/s (trung bình bench) | Full h (ước lượng) |\n|---|---|---|---:|---:|")
    print("\n".join(rows))
    print()
    for lane, hours in sorted(totals.items()):
        if hours is None:
            verdict = "THIẾU SỐ ĐO: có experiment chưa bench hoặc bench lỗi, xem console.log"
        elif hours > args.budget_hours:
            verdict = f"VƯỢT budget {args.budget_hours} h: giảm epoch hoặc chia lane trước khi full"
        else:
            verdict = "ok"
        print(f"lane {lane}: {'—' if hours is None else f'{hours:.1f} h'} -> {verdict}")


if __name__ == "__main__":
    main()
