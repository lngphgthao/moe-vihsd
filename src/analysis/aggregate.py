"""Tổng hợp artifact hiện hành; không đoán metadata từ tên thư mục."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean, stdev


def training_regime(manifest):
    """frozen: chỉ train head; two_stage: khởi tạo từ checkpoint rồi full FT; full_ft: còn lại."""
    if manifest["model"].get("freeze_backbone"):
        return "frozen"
    if manifest.get("initial_checkpoint"):
        return "two_stage"
    return "full_ft"


def collect_runs(root):
    rows = []
    for path in sorted(Path(root).glob("*/manifest.json")):
        manifest = json.loads(path.read_text(encoding="utf-8"))
        row = {key: manifest.get(key) for key in ("run_id", "experiment_id", "seed", "status", "profile", "verification")}
        row["config_fingerprint"] = manifest["config_fingerprint"]
        row["dataset"] = (manifest.get("dataset") or {}).get("id")
        row["backbone"] = manifest["model"]["backbone"]
        row["head"] = manifest["model"]["head"]["type"]
        row["regime"] = training_regime(manifest)
        row["precision"] = manifest.get("precision", "fp32")
        summary_path = path.parent / "summary.json"
        test_path = path.parent / "evaluation/test.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
        test = json.loads(test_path.read_text(encoding="utf-8")) if test_path.exists() else {}
        for split, metrics in (("validation", summary.get("validation", {})), ("test", test)):
            for key in ("macro_f1", "accuracy", "weighted_f1", "loss"):
                row[f"{split}_{key}"] = metrics.get(key)
            for label, value in (metrics.get("per_class_f1") or {}).items():
                row[f"{split}_f1_{label}"] = value
        row["val_test_gap_macro_f1"] = (
            row["validation_macro_f1"] - row["test_macro_f1"]
            if row["validation_macro_f1"] is not None and row["test_macro_f1"] is not None else None)
        row["best_epoch"] = summary.get("best_epoch")
        row["elapsed_seconds"] = (summary.get("cost") or {}).get("elapsed_seconds")
        rows.append(row)
    return rows


def aggregate(rows):
    groups = {}
    for row in rows:
        if row["status"] != "completed" or row["profile"] != "full":
            continue
        key = row["experiment_id"], row["config_fingerprint"]
        group = groups.setdefault(key, [])
        if any(previous["seed"] == row["seed"] for previous in group):
            raise ValueError(f"Multiple completed runs for the same experiment/config/seed: {key}, seed={row['seed']}")
        group.append(row)
    result = []
    for (experiment, fingerprint), group in sorted(groups.items()):
        first = group[0]
        record = {"experiment_id": experiment, "config_fingerprint": fingerprint,
                  "dataset": first.get("dataset"), "head": first.get("head"), "regime": first.get("regime"),
                  "seeds": ",".join(str(r["seed"]) for r in sorted(group, key=lambda r: r["seed"]))}
        for split in ("validation", "test", "val_test_gap"):
            key = "val_test_gap_macro_f1" if split == "val_test_gap" else f"{split}_macro_f1"
            scores = [r[key] for r in group if r.get(key) is not None]
            record[f"{split}_n"] = len(scores)
            record[f"{split}_mean_macro_f1"] = mean(scores) if scores else None
            record[f"{split}_sample_sd"] = stdev(scores) if len(scores) > 1 else None
        result.append(record)
    return result


def write_csv(path, rows):
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        if rows:
            fields = list(dict.fromkeys(key for row in rows for key in row))
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)


def _mean_sd(row, split):
    value, sd = row[f"{split}_mean_macro_f1"], row[f"{split}_sample_sd"]
    if value is None:
        return "—"
    return f"{value:.4f}" + ("" if sd is None else f" ± {sd:.4f}")


def _ordered(grouped):
    return sorted(grouped, key=lambda r: (str(r.get("dataset")), str(r.get("head")),
                                          str(r.get("regime")), r["experiment_id"]))


def markdown_table(grouped):
    """Mean ± sample SD macro F1; n là số run validation thực tế; gap = validation − test."""
    lines = ["| Dataset | Experiment | Head | Regime | n | Val macro F1 | Test macro F1 | Val−test gap |",
             "|---|---|---|---|---:|---:|---:|---:|"]
    for row in _ordered(grouped):
        lines.append(f"| {row.get('dataset') or '—'} | {row['experiment_id']} | {row.get('head') or '—'} | "
                     f"{row.get('regime') or '—'} | {row['validation_n']} | {_mean_sd(row, 'validation')} | "
                     f"{_mean_sd(row, 'test')} | {_mean_sd(row, 'val_test_gap')} |")
    return "\n".join(lines) + "\n"


def latex_table(grouped):
    """Bảng booktabs cho báo cáo/slide; cần \\usepackage{booktabs}."""
    lines = [r"\begin{tabular}{lllrrrr}", r"\toprule",
             r"Dataset & Head & Regime & $n$ & Val macro F1 & Test macro F1 & Gap \\", r"\midrule"]
    for row in _ordered(grouped):
        cells = [str(row.get("dataset") or "--"), str(row.get("head") or "--"),
                 str(row.get("regime") or "--").replace("_", r"\_"), str(row["validation_n"])]
        cells += [_mean_sd(row, split).replace("±", r"$\pm$").replace("—", "--")
                  for split in ("validation", "test", "val_test_gap")]
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description="Aggregate current run artifacts by experiment and configuration.")
    parser.add_argument("--runs-dir", default="runs")
    parser.add_argument("--output-dir", default="runs/analysis")
    args = parser.parse_args(argv)
    rows = collect_runs(args.runs_dir)
    grouped = aggregate(rows)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "runs.csv", rows)
    write_csv(output / "summary.csv", grouped)
    (output / "summary.md").write_text(markdown_table(grouped), encoding="utf-8")
    (output / "summary.tex").write_text(latex_table(grouped), encoding="utf-8")
    print(f"Read {len(rows)} runs; wrote {len(grouped)} groups to {output}")
