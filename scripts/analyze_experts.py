"""Tổng hợp hành vi router nhiều seed từ diagnostics/validation.json (RQ3), không cần checkpoint.

Mỗi run: độ lệch tải (CV của tỉ lệ tải), tải lớn nhất, entropy router chuẩn hóa (chia ln E) và NMI giữa expert được
gán và lớp thật. NMI trừ phần lệch hữu hạn mẫu (E−1)(C−1)/(2N) của thông tin tương hỗ; mỗi example đóng góp k lượt gán
không độc lập nên NMI chỉ để mô tả. Split là validation, checkpoint tốt nhất.

    python scripts/analyze_experts.py --runs ../kaggle_outputs_restored --output-dir runs/analysis/experts --experiments exp-161 exp-164
"""
import argparse
import csv
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts.analyze_paired import load_runs

METRICS = ["load_cv", "max_load", "entropy_normalized", "nmi", "nmi_corrected"]


def routing_metrics(by_class):
    counts = np.array([record["assignment_counts"] for record in by_class.values()], float)  # [C, E]
    examples = np.array([record["example_count"] for record in by_class.values()], float)
    entropy = np.array([record["routing_entropy"] for record in by_class.values()], float)
    classes, experts = counts.shape
    if experts < 2:
        raise ValueError("Cần ít nhất hai expert")
    joint = counts / counts.sum()
    p_class, p_expert = joint.sum(1), joint.sum(0)
    outer = np.outer(p_class, p_expert)
    mask = joint > 0
    information = float((joint[mask] * np.log(joint[mask] / outer[mask])).sum())
    corrected = max(0.0, information - (classes - 1) * (experts - 1) / (2 * counts.sum()))
    def h(p):
        return float(-(p[p > 0] * np.log(p[p > 0])).sum())
    scale = math.sqrt(h(p_class) * h(p_expert))
    return {"load_cv": float(p_expert.std() / p_expert.mean()), "max_load": float(p_expert.max()),
            "entropy_normalized": float((entropy * examples).sum() / examples.sum() / math.log(experts)),
            "nmi": information / scale if scale else 0.0, "nmi_corrected": corrected / scale if scale else 0.0}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", action="append", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--experiments", nargs="*", help="Mặc định: mọi experiment MoE nhiều expert")
    args = parser.parse_args(argv)
    runs, _, _ = load_runs(args.runs)
    rows = []
    for (experiment, seed), run in sorted(runs.items()):
        if args.experiments and experiment not in args.experiments:
            continue
        path = run["folder"] / "diagnostics/validation.json"
        if not path.is_file():
            continue
        by_class = json.loads(path.read_text(encoding="utf-8")).get("by_class") or {}
        if not by_class or len(next(iter(by_class.values())).get("assignment_counts") or []) < 2:
            continue
        rows.append({"experiment_id": experiment, "seed": seed, "run_id": run["run_id"],
                     "test_macro_f1": run["test"], **routing_metrics(by_class)})
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "experts_per_run.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, ["experiment_id", "seed", "run_id", "test_macro_f1", *METRICS])
        writer.writeheader()
        writer.writerows(rows)
    lines = ["| Experiment | n | CV tải | Tải lớn nhất | Entropy / ln E | NMI (đã hiệu chỉnh) |", "|---|---|---|---|---|---|"]
    for experiment in sorted({row["experiment_id"] for row in rows}):
        group = [row for row in rows if row["experiment_id"] == experiment]
        def cell(name):
            values = [row[name] for row in group]
            return f"{np.mean(values):.3f} ± {np.std(values, ddof=1):.3f}" if len(values) > 1 else f"{values[0]:.3f}"
        lines.append(f"| {experiment} | {len(group)} | {cell('load_cv')} | {cell('max_load')} | "
                     f"{cell('entropy_normalized')} | {cell('nmi_corrected')} |")
    (output / "experts.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
