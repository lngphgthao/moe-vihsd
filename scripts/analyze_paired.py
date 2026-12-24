"""So sánh ghép cặp theo seed giữa các experiment từ artifact run (D049–D052).

Mỗi phép so: hiệu số trung bình (điểm phần trăm macro F1), sample SD, CI 95% paired t, p hai phía,
TOST ±margin; Holm trên các phép so chính của từng họ. ``--bootstrap`` thêm CI bootstrap hai tầng
(lấy lại seed và mẫu test) từ evaluation/predictions.json. Chỉ đọc artifact, không sửa run.

    python scripts/analyze_paired.py --runs ../kaggle_outputs_restored --output-dir runs/analysis/paired --bootstrap 2000
"""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

# (họ, chính?, tên, dataset, A, B): hiệu số là A − B.
COMPARISONS = [
    ("RQ1", False, "MoE mean − head gốc", "vihsd", "exp-161", "exp-053"),
    ("RQ1", False, "MoE mean − head gốc", "vianli", "exp-164", "exp-050"),
    ("RQ1", False, "MoE mean − head gốc", "sst2", "exp-176", "exp-064"),
    ("RQ1", False, "MoE mean − head gốc", "mnli", "exp-172", "exp-041"),
    ("RQ1", False, "MoE mean − head gốc", "anli", "exp-179", "exp-044"),
    ("RQ1", False, "MoE mean − head gốc, frozen", "vihsd", "exp-158", "exp-077"),
    ("RQ1", False, "MoE mean − head gốc, frozen", "vianli", "exp-162", "exp-080"),
    ("D049", True, "Routing: MoE cls − MLP cls", "vianli", "exp-166", "exp-182"),
    ("D049", True, "Routing: MoE cls − MLP cls", "vihsd", "exp-165", "exp-183"),
    ("D049", True, "Routing: MoE cls − MLP cls", "sst2", "exp-185", "exp-186"),
    ("D049", True, "Routing: MoE mean − MLP mean, frozen", "vihsd", "exp-158", "exp-184"),
    ("D049", False, "MoE cls − head gốc", "vianli", "exp-166", "exp-180"),
    ("D049", False, "MoE cls − head gốc", "vihsd", "exp-165", "exp-181"),
    ("D049", False, "MoE cls − head gốc", "sst2", "exp-185", "exp-064"),
    ("D049", False, "MoE cls − head gốc, frozen", "vihsd", "exp-167", "exp-077"),
    ("D049", False, "Pooling: MoE mean − MoE cls", "vianli", "exp-164", "exp-166"),
    ("D049", False, "Pooling: MoE mean − MoE cls", "vihsd", "exp-161", "exp-165"),
    ("D049", False, "Pooling: MoE mean − MoE cls", "sst2", "exp-176", "exp-185"),
    ("D049", False, "Pooling: MoE mean − MoE cls, frozen", "vihsd", "exp-158", "exp-167"),
    ("D050-B", True, "Router học − router cố định", "vianli", "exp-187", "exp-189"),
    ("D050-B", True, "Router học − router cố định", "vihsd", "exp-188", "exp-190"),
    ("D050-B", False, "Balance 0.1 − 0", "vianli", "exp-166", "exp-187"),
    ("D050-B", False, "Balance 0.1 − 0", "vihsd", "exp-165", "exp-188"),
    ("D050-C", True, "Pooling: MLP mean − MLP cls", "vianli", "exp-191", "exp-182"),
    ("D050-C", True, "Pooling: MLP mean − MLP cls", "vihsd", "exp-192", "exp-183"),
    ("D051-A", True, "Routing: MoE cls − MLP cls", "anli", "exp-193", "exp-194"),
    ("D051-A", True, "Routing: MoE mean − MLP mean", "anli", "exp-179", "exp-195"),
    ("D051-A", True, "Routing: MoE mean − MLP mean", "mnli", "exp-172", "exp-196"),
    ("D051-A", True, "Routing: MoE mean − MLP mean", "sst2", "exp-176", "exp-197"),
    ("D051-A", True, "Routing: MoE cls − MLP cls, frozen", "sst2", "exp-199", "exp-200"),
    ("D051-A", True, "Routing: MoE mean − MLP mean, frozen", "sst2", "exp-174", "exp-201"),
    ("D051-A", True, "Routing: MoE cls − MLP cls, frozen", "vihsd", "exp-167", "exp-202"),
    ("D051-B", True, "Router học − router cố định, frozen", "vihsd", "exp-203", "exp-204"),
    ("D051-B", False, "Balance 0.1 − 0, frozen", "vihsd", "exp-158", "exp-203"),
    ("D051-C", False, "MoE mean − head gốc, frozen", "sst2", "exp-174", "exp-198"),
    ("D051-C", False, "MoE cls − head gốc, frozen", "sst2", "exp-199", "exp-198"),
    ("D051-C", False, "Pooling: MoE mean − MoE cls", "anli", "exp-179", "exp-193"),
    ("D051-C", False, "Pooling: MLP mean − MLP cls", "anli", "exp-195", "exp-194"),
    ("D051-C", False, "Pooling: MLP mean − MLP cls", "sst2", "exp-197", "exp-186"),
    ("D051-C", False, "Pooling: MoE mean − MoE cls, frozen", "sst2", "exp-174", "exp-199"),
    ("D051-C", False, "Pooling: MLP mean − MLP cls, frozen", "sst2", "exp-201", "exp-200"),
    ("D051-C", False, "Pooling: MLP mean − MLP cls, frozen", "vihsd", "exp-184", "exp-202"),
    ("D052-A", True, "k: top-1 − top-2", "vianli", "exp-210", "exp-166"),
    ("D052-A", True, "k: top-1 − top-2", "vihsd", "exp-205", "exp-165"),
    ("D052-A", True, "k: top-4 − top-2", "vianli", "exp-211", "exp-166"),
    ("D052-A", True, "k: top-4 − top-2", "vihsd", "exp-206", "exp-165"),
    ("D052-A", True, "Router ReLU − top-2", "vianli", "exp-212", "exp-166"),
    ("D052-A", True, "Router ReLU − top-2", "vihsd", "exp-207", "exp-165"),
    ("D052-B", True, "E: 2 − 4", "vianli", "exp-213", "exp-166"),
    ("D052-B", True, "E: 2 − 4", "vihsd", "exp-208", "exp-165"),
    ("D052-B", True, "E: 8 − 4", "vianli", "exp-214", "exp-166"),
    ("D052-B", True, "E: 8 − 4", "vihsd", "exp-209", "exp-165"),
    ("D052-C", False, "k: top-1 − top-4", "vianli", "exp-210", "exp-211"),
    ("D052-C", False, "k: top-1 − top-4", "vihsd", "exp-205", "exp-206"),
    ("D052-C", False, "E: 2 − 1 (MLP)", "vianli", "exp-213", "exp-182"),
    ("D052-C", False, "E: 2 − 1 (MLP)", "vihsd", "exp-208", "exp-183"),
    ("D052-C", False, "E: 8 − 1 (MLP)", "vianli", "exp-214", "exp-182"),
    ("D052-C", False, "E: 8 − 1 (MLP)", "vihsd", "exp-209", "exp-183"),
]
FIELDS = ["family", "primary", "comparison", "dataset", "a", "b", "metric", "n", "mean", "sd", "ci_low", "ci_high",
          "p", "p_holm", "p_tost", "equivalent", "boot_low", "boot_high"]


def load_runs(sources):
    """{(experiment, seed): run}; bỏ run chưa xong, smoke, dừng sớm hoặc thiếu test. Trùng thì giữ run mới nhất."""
    runs, skipped, duplicates = {}, [], []
    for source in sources:
        for path in sorted(Path(source).rglob("manifest.json")):
            manifest = json.loads(path.read_text(encoding="utf-8"))
            folder = path.parent
            if manifest.get("profile") != "full":
                continue
            test, summary = folder / "evaluation/test.json", folder / "summary.json"
            early = (manifest.get("time_budget") or {}).get("stopped_early")
            if manifest.get("status") != "completed" or early or not test.is_file() or not summary.is_file():
                skipped.append(manifest.get("run_id"))
                continue
            key = (manifest["experiment_id"], int(manifest["seed"]))
            run = {"run_id": manifest["run_id"], "started": manifest.get("started_at", ""), "folder": folder,
                   "commit": manifest.get("git_commit"),
                   "test": json.loads(test.read_text(encoding="utf-8"))["macro_f1"],
                   "validation": json.loads(summary.read_text(encoding="utf-8"))["validation"]["macro_f1"]}
            old = runs.get(key)
            if old and old["run_id"] != run["run_id"]:
                duplicates.append((key, old["run_id"], run["run_id"]))
            if not old or run["started"] >= old["started"]:
                runs[key] = run
    return runs, skipped, duplicates


def paired(differences, margin):
    d = np.asarray(differences, float)
    n, mean, sd = len(d), d.mean(), d.std(ddof=1)
    se = sd / math.sqrt(n)
    if se == 0:
        raise ValueError("Mọi hiệu số bằng nhau: không tính được kiểm định t")
    half = stats.t.ppf(0.975, n - 1) * se
    p_tost = max(stats.t.sf((mean + margin) / se, n - 1), stats.t.cdf((mean - margin) / se, n - 1))
    return {"n": n, "mean": mean, "sd": sd, "ci_low": mean - half, "ci_high": mean + half,
            "p": 2 * stats.t.sf(abs(mean) / se, n - 1), "p_tost": p_tost, "equivalent": bool(p_tost < 0.05)}


def holm(values):
    order, adjusted, running = np.argsort(values), [0.0] * len(values), 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (len(values) - rank) * values[index]))
        adjusted[index] = running
    return adjusted


def weighted_macro_f1(labels, predictions, weights):
    """labels [N], predictions [S, N], weights [B, N] → macro F1 [B, S], cùng quy ước zero_division=0."""
    classes = np.unique(np.concatenate([labels, predictions.ravel()]))
    scores = []
    for c in classes:
        truth, guess = labels == c, predictions == c
        tp = weights @ (guess & truth).T.astype(np.float32)
        total = weights @ guess.T.astype(np.float32) + (weights @ truth.astype(np.float32))[:, None]
        scores.append(np.divide(2 * tp, total, out=np.zeros_like(tp), where=total > 0))
    return np.mean(scores, axis=0)


def bootstrap_ci(pairs, samples, seed=0):
    def predictions(run):
        items = json.loads((run["folder"] / "evaluation/predictions.json").read_text(encoding="utf-8"))["predictions"]
        return np.array([i["label"] for i in items]), np.array([i["prediction"] for i in items])
    a, b = zip(*[(predictions(x), predictions(y)) for x, y in pairs])
    labels = a[0][0]
    if any(not np.array_equal(labels, item[0]) for item in (*a, *b)):
        raise ValueError("Thứ tự nhãn test khác nhau giữa các run")
    rng, n = np.random.default_rng(seed), len(labels)
    first, second = np.stack([x[1] for x in a]), np.stack([x[1] for x in b])
    values = []
    for start in range(0, samples, 250):  # chia khối để không giữ ma trận trọng số lớn
        size = min(250, samples - start)
        weights = rng.multinomial(n, np.full(n, 1 / n), size=size).astype(np.float32)
        difference = weighted_macro_f1(labels, first, weights) - weighted_macro_f1(labels, second, weights)
        picks = rng.integers(0, len(pairs), size=(size, len(pairs)))
        values.append(np.take_along_axis(difference, picks, axis=1).mean(axis=1))
    return 100 * np.quantile(np.concatenate(values), [0.025, 0.975])


def exclude_examples(runs, experiments, overlap):
    """Tính lại macro F1 test sau khi bỏ các chỉ số; trả bản sao chỉ gồm các experiment đã chọn."""
    labels = np.array(overlap["labels"])
    keep = np.ones(len(labels), bool)
    keep[overlap["indices"]] = False
    result = {}
    for (experiment, seed), run in runs.items():
        if experiment not in experiments:
            continue
        items = json.loads((run["folder"] / "evaluation/predictions.json").read_text(encoding="utf-8"))["predictions"]
        if not np.array_equal(labels, [i["label"] for i in items]):
            raise ValueError(f"{run['run_id']}: thứ tự nhãn test khác dữ liệu")
        predictions = np.array([[i["prediction"] for i in items]])
        score = weighted_macro_f1(labels, predictions, keep[None].astype(np.float32))[0, 0]
        result[experiment, seed] = {**run, "test": float(score)}
    return result


def analyze(runs, margin=1.0, bootstrap=0, comparisons=COMPARISONS):
    rows = []
    for family, primary, name, dataset, a, b in comparisons:
        seeds = sorted({s for e, s in runs if e == a} & {s for e, s in runs if e == b})
        for metric in ("test", "validation"):
            row = {"family": family, "primary": primary, "comparison": name, "dataset": dataset, "a": a, "b": b,
                   "metric": metric, "n": len(seeds)}
            if len(seeds) >= 3:
                row.update(paired([100 * (runs[a, s][metric] - runs[b, s][metric]) for s in seeds], margin))
                if bootstrap and metric == "test":
                    low, high = bootstrap_ci([(runs[a, s], runs[b, s]) for s in seeds], bootstrap)
                    row.update(boot_low=low, boot_high=high)
            rows.append(row)
    for family in {row["family"] for row in rows}:
        group = [r for r in rows if r["family"] == family and r["primary"] and r["metric"] == "test"]
        if group and all("p" in r for r in group):  # Holm chỉ tính khi đủ mọi phép so chính của họ
            for row, value in zip(group, holm([r["p"] for r in group])):
                row["p_holm"] = value
    return rows


def markdown(rows):
    lines = ["| Họ | Phép so | Dataset | n | Hiệu số | CI 95% | CI bootstrap | p | p Holm | TOST |", "|" + "---|" * 10]
    for r in rows:
        if r["metric"] != "test":
            continue
        if "mean" not in r:
            lines.append(f"| {r['family']} | {r['comparison']} | {r['dataset']} | {r['n']} | chưa đủ dữ liệu ||||||")
            continue
        boot = f"[{r['boot_low']:+.2f}; {r['boot_high']:+.2f}]" if "boot_low" in r else ""
        adjusted = f"{r['p_holm']:.4f}" if "p_holm" in r else ""
        lines.append(f"| {r['family']}{' (chính)' if r['primary'] else ''} | {r['comparison']} | {r['dataset']} | {r['n']} | "
                     f"{r['mean']:+.2f} ± {r['sd']:.2f} | [{r['ci_low']:+.2f}; {r['ci_high']:+.2f}] | {boot} | {r['p']:.4f} | "
                     f"{adjusted} | {'tương đương' if r['equivalent'] else 'không đạt'} |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", action="append", required=True, help="Thư mục chứa run, tìm đệ quy; lặp lại được")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--margin", type=float, default=1.0, help="Biên TOST, điểm phần trăm")
    parser.add_argument("--bootstrap", type=int, default=0, help="Số lần bootstrap; 0 là tắt")
    parser.add_argument("--exclude-test-indices", help="JSON từ find_test_overlap.py; chỉ phân tích dataset tương ứng")
    parser.add_argument("--dataset", help="Chỉ các phép so của dataset này; bắt buộc khi loại mẫu test")
    args = parser.parse_args(argv)
    if args.exclude_test_indices and (not args.dataset or args.bootstrap):
        parser.error("--exclude-test-indices cần --dataset và không dùng cùng --bootstrap")
    comparisons = [c for c in COMPARISONS if args.dataset in (None, c[3])]
    runs, skipped, duplicates = load_runs(args.runs)
    if args.exclude_test_indices:
        overlap = json.loads(Path(args.exclude_test_indices).read_text(encoding="utf-8"))
        runs = exclude_examples(runs, {e for c in comparisons for e in c[4:]}, overlap)
    rows = analyze(runs, args.margin, args.bootstrap, comparisons)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "paired.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    (output / "paired.md").write_text(markdown(rows), encoding="utf-8")
    print(markdown(rows))
    print(f"{len(runs)} run dùng được; {len(skipped)} run full bị bỏ; {len(duplicates)} cặp trùng experiment+seed")
    for key, old, new in duplicates:
        print("  trùng", key, old, new)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
