"""Phân tích hành vi routing của MoE head từ checkpoint đã lưu (chỉ inference).

Đọc artifact của một run hoàn thành (giống evaluate.py), chạy lại split được chọn với
best checkpoint, rồi ghi vào ``<run_dir>/analysis/routing_<split>/``:

- ``per_example.csv``: nhãn, dự đoán, độ tự tin, số token, xác suất router của từng expert,
  gate từng expert, số expert active, expert chính, (top-k) expert được chọn và trọng số,
  entropy, (tùy chọn) văn bản giải mã từ input_ids.
- ``summary.json``: tải expert, entropy, expert × class, NMI/Cramér's V giữa expert top-1
  và nhãn, chất lượng theo nhóm expert, quan hệ với độ dài câu, số tham số head.
- ``expert_by_class.csv`` và bốn hình PNG.

Truyền nhiều ``--run-dir`` (ví dụ các seed) và ``--table`` để ghi thêm bảng một dòng mỗi run.
Mặc định phân tích validation; test chỉ dùng để báo cáo, không dùng chọn cấu hình.
Routing ở đây theo example (vector đã pool), không phải theo token.

Hỗ trợ router top-k và router ReLU (D035). Mọi thống kê tải tính từ ``active_mask`` [B, E];
"expert chính" là argmax gate. Với ReLU, số expert active thay đổi theo example; example không có
expert nào được tách riêng (``zero_active``) và không tham gia bảng expert × lớp, NMI, entropy.
Với ReLU, "xác suất router" là gate đã chuẩn hóa theo hàng.
"""
import argparse
import csv
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.metrics import compute_classification_metrics  # noqa: E402
from src.models.factory import build_model, model_inputs_from_batch  # noqa: E402
from src.training.engine import autocast, prepare_run_data, resolve_precision  # noqa: E402
from src.utils import load_config, set_seed  # noqa: E402
from src.utils.artifacts import now, write_json  # noqa: E402

LOW_LOAD_THRESHOLD = 0.01  # expert nhận < 1% lượt chọn được coi là gần như không dùng
COLORS = {"correct": "#257de0", "incorrect": "#f47230", "bar": "#257de0",
          "text": "#191919", "muted": "#666666", "grid": "#e6e6e6"}


# --------------------------------------------------------------------------- thu thập

def collect_routing(model, loader, device, precision=None, tokenizer=None):
    """Chạy inference, trả về mảng theo example. Thứ tự giữ nguyên thứ tự split."""
    model.eval()
    out = {"labels": [], "predictions": [], "confidence": [], "lengths": [],
           "probabilities": [], "gates": [], "active_mask": [], "top_indices": [], "routing_weights": [],
           "texts": []}
    with torch.no_grad():
        for batch in loader:
            inputs = model_inputs_from_batch(batch, device)
            with autocast(device, precision):
                logits, aux = model(**inputs)
            if "probabilities" not in aux or "gates" not in aux or "active_mask" not in aux:
                raise ValueError("Model không trả routing aux; chỉ phân tích được head.type=moe")
            class_probs = logits.float().softmax(-1)
            out["labels"].append(batch["labels"].cpu())
            out["predictions"].append(class_probs.argmax(-1).cpu())
            out["confidence"].append(class_probs.max(-1).values.cpu())
            mask = inputs["attention_mask"].cpu()
            out["lengths"].append(mask.sum(-1))
            out["probabilities"].append(aux["probabilities"].float().cpu())
            out["gates"].append(aux["gates"].float().cpu())
            out["active_mask"].append(aux["active_mask"].cpu())
            if "top_indices" in aux:
                out["top_indices"].append(aux["top_indices"].cpu())
                out["routing_weights"].append(aux["routing_weights"].float().cpu())
            if "fallback_mask" in aux:
                out.setdefault("fallback_mask", []).append(aux["fallback_mask"].cpu())
            if tokenizer is not None:
                ids = inputs["input_ids"].cpu()
                out["texts"].extend(tokenizer.decode(row[m.bool()].tolist(), skip_special_tokens=True)
                                    for row, m in zip(ids, mask))
    arrays = {key: torch.cat(value).numpy() for key, value in out.items() if key != "texts" and value}
    arrays["texts"] = out["texts"] or None
    return arrays


# --------------------------------------------------------------------------- tóm tắt

def _entropy(p, axis=-1):
    return -(p * np.log(np.clip(p, 1e-12, None))).sum(axis)


def _cramers_v(table):
    table = np.asarray(table, dtype=float)
    table = table[table.sum(1) > 0][:, table.sum(0) > 0]
    if min(table.shape) < 2:
        return 0.0
    expected = table.sum(1, keepdims=True) * table.sum(0, keepdims=True) / table.sum()
    chi2 = ((table - expected) ** 2 / expected).sum()
    return float(math.sqrt(chi2 / (table.sum() * (min(table.shape) - 1))))


def _spearman(x, y):
    from scipy.stats import spearmanr
    if np.std(x) == 0 or np.std(y) == 0:
        return None
    rho, p = spearmanr(x, y)
    return {"rho": float(rho), "p_value": float(p)}


def head_parameter_counts(head, mean_active_experts=None):
    """Tổng tham số head và tham số dùng cho một example (router + expert active + shared + classifier).

    Top-k: k expert mỗi example. ReLU: số expert thay đổi nên dùng trung bình thực đo
    ``mean_active_experts`` trên split đang phân tích (số thực, không làm tròn).
    """
    total = sum(p.numel() for p in head.parameters())
    per_expert = sum(p.numel() for p in head.experts[0].parameters())
    fixed = sum(p.numel() for p in (*head.router.parameters(), *head.classifier.parameters()))
    if head.shared_expert is not None:
        fixed += sum(p.numel() for p in head.shared_expert.parameters())
    projection = getattr(head, "input_projection", None)
    if projection is not None:
        fixed += sum(p.numel() for p in projection.parameters())
    selection = getattr(head, "router_selection", "top_k")
    if selection == "top_k":
        active = int(fixed + head.top_k * per_expert)
    elif mean_active_experts is None:
        active = None
    else:
        active = float(fixed + mean_active_experts * per_expert)
    return {"total": int(total), "active_per_example": active,
            "router_selection": selection, "num_experts": head.num_experts, "top_k": head.top_k,
            "mean_active_experts": mean_active_experts, "expert_hidden_dim": head.expert_hidden_dim,
            "shared_expert": head.shared_expert is not None,
            "projection_scope": getattr(head, "projection_scope", "none")}


def ensure_dense_routing(arrays):
    """Bổ sung ``gates``/``active_mask`` từ ``top_indices``/``routing_weights`` nếu thiếu (dữ liệu trước D035)."""
    if "active_mask" in arrays and "gates" in arrays:
        return arrays
    top, weights = arrays["top_indices"], arrays["routing_weights"]
    n, num_experts = arrays["probabilities"].shape
    gates = np.zeros((n, num_experts))
    np.put_along_axis(gates, top, weights, axis=1)
    active = np.zeros((n, num_experts), dtype=bool)
    np.put_along_axis(active, top, True, axis=1)
    return {**arrays, "gates": gates, "active_mask": active}


def primary_experts(arrays):
    """Expert chính của mỗi example: argmax gate; -1 nếu example không có expert active."""
    active = arrays["active_mask"].astype(bool)
    primary = np.where(active, arrays["gates"], -np.inf).argmax(1)
    return np.where(active.any(1), primary, -1)


def summarize_routing(arrays, label_names):
    from sklearn.metrics import normalized_mutual_info_score
    arrays = ensure_dense_routing(arrays)
    labels, preds = arrays["labels"], arrays["predictions"]
    probs = arrays["probabilities"]
    active = arrays["active_mask"].astype(bool)
    n, num_experts = probs.shape
    top_k = int(arrays["top_indices"].shape[1]) if "top_indices" in arrays else None
    top1 = primary_experts(arrays)
    routed = top1 >= 0
    correct = labels == preds
    entropy = _entropy(probs)
    max_entropy = math.log(num_experts) if num_experts > 1 else 1.0
    active_counts = active.sum(1)

    assignments = active.sum(0)
    load = assignments / max(assignments.sum(), 1)
    top1_counts = np.bincount(top1[routed], minlength=num_experts)
    by_class = np.zeros((len(label_names), num_experts), dtype=int)
    np.add.at(by_class, (labels[routed], top1[routed]), 1)
    class_totals = by_class.sum(1, keepdims=True)
    expert_totals = by_class.sum(0, keepdims=True)

    per_expert = []
    for e in range(num_experts):
        member = top1 == e
        row = {"expert": e, "load_fraction": float(load[e]), "top1_fraction": float(top1_counts[e] / n),
               "active_fraction": float(active[:, e].mean()),
               "mean_router_probability": float(probs[:, e].mean()), "top1_examples": int(member.sum())}
        if member.any():
            metrics = compute_classification_metrics(labels[member], preds[member], label_names)
            row.update(accuracy=metrics["accuracy"], macro_f1=metrics["macro_f1"],
                       mean_length=float(arrays["lengths"][member].mean()),
                       mean_confidence=float(arrays["confidence"][member].mean()))
        per_expert.append(row)

    def _mean(values):
        return float(values.mean()) if len(values) else None

    overall = compute_classification_metrics(labels, preds, label_names)
    summary = {
        "scope": "example (pooled representation), not token",
        "num_examples": int(n), "num_experts": int(num_experts), "top_k": top_k,
        "router_selection": "top_k" if top_k is not None else "relu",
        "active_experts": {
            "mean": float(active_counts.mean()),
            "histogram": np.bincount(active_counts, minlength=num_experts + 1).tolist(),
            "zero_active_fraction": float((~routed).mean()),
            "sparsity": float(1.0 - active.mean()),
            "fallback_fraction": (float(arrays["fallback_mask"].mean()) if "fallback_mask" in arrays else None),
        },
        "classification": {"accuracy": overall["accuracy"], "macro_f1": overall["macro_f1"],
                           "per_class_f1": overall["per_class_f1"]},
        "load": {
            "fractions": load.tolist(),
            "coefficient_of_variation": float(load.std() / load.mean()),
            "max_over_uniform": float(load.max() * num_experts),
            "experts_below_1pct": [int(e) for e in np.flatnonzero(load < LOW_LOAD_THRESHOLD)],
        },
        "entropy": {
            "scope": "examples with at least one active expert",
            "mean": _mean(entropy[routed]),
            "normalized_mean": (_mean(entropy[routed]) / max_entropy
                                if num_experts > 1 and routed.any() else 0.0),
            "mean_correct": _mean(entropy[routed & correct]),
            "mean_incorrect": _mean(entropy[routed & ~correct]),
            "spearman_vs_length": _spearman(arrays["lengths"][routed], entropy[routed]),
            "spearman_vs_confidence": _spearman(arrays["confidence"][routed], entropy[routed]),
        },
        "top1_margin_mean": (_mean((np.sort(probs, 1)[:, -1] - np.sort(probs, 1)[:, -2])[routed])
                             if num_experts > 1 else None),
        "expert_by_class": {
            "counts": by_class.tolist(),
            "p_expert_given_class": (by_class / np.clip(class_totals, 1, None)).tolist(),
            "p_class_given_expert": (by_class / np.clip(expert_totals, 1, None)).T.tolist(),
        },
        "association": {
            "scope": "examples with at least one active expert; expert = argmax gate",
            "nmi_top1_vs_label": float(normalized_mutual_info_score(labels[routed], top1[routed])),
            "nmi_top1_vs_prediction": float(normalized_mutual_info_score(preds[routed], top1[routed])),
            "cramers_v_top1_vs_label": _cramers_v(by_class),
            "note": "NMI/Cramér's V = 0 nghĩa là expert top-1 độc lập với nhãn; 1 là tách hoàn toàn.",
        },
        "per_expert": per_expert,
        "label_names": list(label_names),
    }
    return summary


# --------------------------------------------------------------------------- hình

def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(COLORS["muted"])
    ax.tick_params(colors=COLORS["text"], labelsize=9)
    ax.yaxis.grid(True, color=COLORS["grid"], linewidth=0.8)
    ax.set_axisbelow(True)


def plot_routing(summary, arrays, out_dir, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = summary["label_names"]
    num_experts = summary["num_experts"]
    experts = [f"E{e}" for e in range(num_experts)]
    plt.rcParams.update({"font.size": 10, "text.color": COLORS["text"], "axes.labelcolor": COLORS["text"]})

    # 1. P(expert | class): mỗi hàng là một lớp, tổng hàng = 1. Một hue, nhạt -> đậm.
    matrix = np.asarray(summary["expert_by_class"]["p_expert_given_class"])
    counts = np.asarray(summary["expert_by_class"]["counts"])
    fig, ax = plt.subplots(figsize=(1.2 * num_experts + 2.6, 0.6 * len(names) + 1.6))
    image = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for (i, j), value in np.ndenumerate(matrix):
        ax.text(j, i, f"{value:.2f}\n(n={counts[i, j]})", ha="center", va="center", fontsize=8,
                color="white" if value > 0.55 else COLORS["text"])
    ax.set_xticks(range(num_experts), experts)
    ax.set_yticks(range(len(names)), names)
    ax.set_xlabel("Expert chính (argmax gate)")
    ax.set_title(f"P(expert | lớp thật) — {title}", fontsize=10)
    fig.colorbar(image, ax=ax, fraction=0.04)
    fig.tight_layout()
    fig.savefig(out_dir / "expert_by_class.png", dpi=200)
    plt.close(fig)

    # 2. Tải expert so với mức đều.
    fig, ax = plt.subplots(figsize=(1.0 * num_experts + 2.4, 3.2))
    load = summary["load"]["fractions"]
    ax.bar(experts, load, color=COLORS["bar"], width=0.6, edgecolor="white", linewidth=2)
    ax.axhline(1 / num_experts, color=COLORS["muted"], linestyle="--", linewidth=1)
    ax.text(-0.45, 1 / num_experts, "mức đều", va="bottom", ha="left",
            color=COLORS["muted"], fontsize=8)
    for x, value in enumerate(load):
        ax.text(x, value, f"{value:.1%}", ha="center", va="bottom", fontsize=8)
    ax.set_ylabel("Tỉ lệ lượt chọn (expert active)")
    ax.set_title(f"Tải expert — {title}", fontsize=10)
    _style(ax)
    fig.tight_layout()
    fig.savefig(out_dir / "expert_load.png", dpi=200)
    plt.close(fig)

    if num_experts > 1:
        # 3. Entropy routing: đúng vs sai, hai histogram chồng có viền.
        routed = primary_experts(arrays) >= 0
        entropy = _entropy(arrays["probabilities"])[routed]
        correct = (arrays["labels"] == arrays["predictions"])[routed]
        bins = np.linspace(0, math.log(num_experts), 31)
        fig, ax = plt.subplots(figsize=(5.4, 3.2))
        for mask, key, label in ((correct, "correct", "Dự đoán đúng"), (~correct, "incorrect", "Dự đoán sai")):
            if mask.any():
                ax.hist(entropy[mask], bins=bins, density=True, histtype="stepfilled", alpha=0.35,
                        color=COLORS[key], edgecolor=COLORS[key], linewidth=2, label=f"{label} (n={mask.sum()})")
        ax.set_xlabel("Entropy phân phối router (nat)")
        ax.set_ylabel("Mật độ")
        ax.set_title(f"Entropy routing — {title}", fontsize=10)
        ax.legend(frameon=False, fontsize=8)
        _style(ax)
        fig.tight_layout()
        fig.savefig(out_dir / "routing_entropy.png", dpi=200)
        plt.close(fig)

    # 4. Số token theo expert top-1.
    primary = primary_experts(arrays)
    groups = [arrays["lengths"][primary == e] for e in range(num_experts)]
    used = [(name, g) for name, g in zip(experts, groups) if len(g)]
    fig, ax = plt.subplots(figsize=(1.0 * num_experts + 2.4, 3.2))
    box = ax.boxplot([g for _, g in used], widths=0.5, patch_artist=True, showfliers=False,
                     medianprops={"color": COLORS["text"], "linewidth": 2})
    for patch in box["boxes"]:
        patch.set(facecolor="#cce3fd", edgecolor=COLORS["bar"])
    ax.set_xticks(range(1, len(used) + 1), [f"{name}\n(n={len(g)})" for name, g in used])
    ax.set_ylabel("Số token (sau truncation)")
    ax.set_title(f"Độ dài đầu vào theo expert chính — {title}", fontsize=10)
    _style(ax)
    fig.tight_layout()
    fig.savefig(out_dir / "length_by_expert.png", dpi=200)
    plt.close(fig)


# --------------------------------------------------------------------------- ghi file

def write_per_example(arrays, path):
    probs, gates, active = arrays["probabilities"], arrays["gates"], arrays["active_mask"].astype(bool)
    top, weights = arrays.get("top_indices"), arrays.get("routing_weights")
    choices = top.shape[1] if top is not None else 0
    entropy = _entropy(probs)
    primary = primary_experts(arrays)
    header = (["index", "label", "prediction", "correct", "confidence", "num_tokens", "routing_entropy",
               "num_active_experts", "primary_expert"]
              + [f"p_expert_{e}" for e in range(probs.shape[1])]
              + [f"gate_expert_{e}" for e in range(probs.shape[1])]
              + [f"choice_{c}_expert" for c in range(choices)]
              + [f"choice_{c}_weight" for c in range(choices)])
    texts = arrays.get("texts")
    if texts:
        header.append("text")
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        for i in range(len(probs)):
            row = [i, int(arrays["labels"][i]), int(arrays["predictions"][i]),
                   int(arrays["labels"][i] == arrays["predictions"][i]), f"{arrays['confidence'][i]:.6f}",
                   int(arrays["lengths"][i]), f"{entropy[i]:.6f}", int(active[i].sum()), int(primary[i]),
                   *(f"{v:.6f}" for v in probs[i]), *(f"{v:.6f}" for v in gates[i])]
            if choices:
                row += [*(int(v) for v in top[i]), *(f"{v:.6f}" for v in weights[i])]
            if texts:
                row.append(texts[i])
            writer.writerow(row)


def write_expert_by_class(summary, path):
    names = summary["label_names"]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["true_class", *[f"E{e}_count" for e in range(summary["num_experts"])],
                         *[f"E{e}_p_expert_given_class" for e in range(summary["num_experts"])]])
        for name, counts, probs in zip(names, summary["expert_by_class"]["counts"],
                                       summary["expert_by_class"]["p_expert_given_class"]):
            writer.writerow([name, *counts, *(f"{p:.4f}" for p in probs)])


# --------------------------------------------------------------------------- run

def load_run_model(run_dir, device):
    run_dir = Path(run_dir)
    config = load_config(run_dir / "resolved_config.yaml")
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("status") != "completed":
        raise ValueError(f"Run chưa hoàn thành: {run_dir}")
    if config["model"].get("head", {}).get("type") != "moe":
        raise ValueError(f"{run_dir.name}: head.type không phải moe, không có router để phân tích")
    hf_config = json.loads((run_dir / "hf_config.json").read_text(encoding="utf-8"))
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    checkpoint = (run_dir / summary["checkpoint"]).resolve()
    if not checkpoint.is_relative_to(run_dir.resolve()):
        raise ValueError("Checkpoint phải nằm trong run đã chọn")
    from safetensors.torch import load_file
    labels = json.loads((run_dir / "labels.json").read_text(encoding="utf-8"))
    model = build_model(config["model"], num_labels=len(labels["label_names"]), hf_config=hf_config).to(device)
    model.load_state_dict(load_file(str(checkpoint), device=str(device)))
    model.eval()
    return config, manifest, summary, labels["label_names"], model


def analyze_run(run_dir, split="validation", output_dir=None, include_text=True, device=None):
    run_dir = Path(run_dir)
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config, manifest, run_summary, label_names, model = load_run_model(run_dir, device)
    set_seed(int(config["seed"]))
    bundle = prepare_run_data(config, final=True)
    if bundle.label_names != label_names:
        raise ValueError("Ánh xạ nhãn của dữ liệu khác lúc train")
    saved_data = manifest.get("data_provenance")
    if saved_data and bundle.provenance != saved_data:
        raise ValueError("Provenance dữ liệu/tokenizer khác lúc train")
    precision = resolve_precision(config["training"], device)
    arrays = collect_routing(model, bundle.loaders[split], device, precision,
                             bundle.tokenizer if include_text else None)
    summary = summarize_routing(arrays, label_names)
    summary.update(run_id=manifest.get("run_id", run_dir.name), experiment_id=config.get("experiment_id"),
                   dataset=config["dataset"].get("id"), seed=config.get("seed"), split=split,
                   checkpoint=run_summary["checkpoint"], best_epoch=run_summary.get("best_epoch"),
                   precision=precision or "fp32", analyzed_at=now(),
                   head_parameters=head_parameter_counts(model.head, summary["active_experts"]["mean"]))
    out = Path(output_dir) if output_dir else run_dir / "analysis" / f"routing_{split}"
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "summary.json", summary)
    write_per_example(arrays, out / "per_example.csv")
    write_expert_by_class(summary, out / "expert_by_class.csv")
    plot_routing(summary, arrays, out, f"{summary['run_id']} ({summary['dataset']}, {split})")
    return summary, out


TABLE_COLUMNS = ["run_id", "experiment_id", "dataset", "seed", "split", "router_selection", "num_experts", "top_k",
                 "active_experts_mean", "zero_active_fraction", "macro_f1",
                 "load_cv", "max_load_over_uniform", "experts_below_1pct", "entropy_normalized",
                 "entropy_correct", "entropy_incorrect", "nmi_top1_vs_label", "cramers_v_top1_vs_label",
                 "head_params_total", "head_params_active"]


def table_row(s):
    return {"run_id": s["run_id"], "experiment_id": s["experiment_id"], "dataset": s["dataset"],
            "seed": s["seed"], "split": s["split"], "router_selection": s["router_selection"],
            "num_experts": s["num_experts"], "top_k": s["top_k"],
            "active_experts_mean": s["active_experts"]["mean"],
            "zero_active_fraction": s["active_experts"]["zero_active_fraction"],
            "macro_f1": s["classification"]["macro_f1"],
            "load_cv": s["load"]["coefficient_of_variation"],
            "max_load_over_uniform": s["load"]["max_over_uniform"],
            "experts_below_1pct": len(s["load"]["experts_below_1pct"]),
            "entropy_normalized": s["entropy"]["normalized_mean"],
            "entropy_correct": s["entropy"]["mean_correct"], "entropy_incorrect": s["entropy"]["mean_incorrect"],
            "nmi_top1_vs_label": s["association"]["nmi_top1_vs_label"],
            "cramers_v_top1_vs_label": s["association"]["cramers_v_top1_vs_label"],
            "head_params_total": s["head_parameters"]["total"],
            "head_params_active": s["head_parameters"]["active_per_example"]}


def main(argv=None):
    parser = argparse.ArgumentParser(description="Phân tích routing MoE head từ checkpoint của run đã hoàn thành.")
    parser.add_argument("--run-dir", action="append", required=True, help="Lặp lại để phân tích nhiều run.")
    parser.add_argument("--split", choices=["validation", "test"], default="validation",
                        help="Mặc định validation; test chỉ để báo cáo, không dùng chọn cấu hình.")
    parser.add_argument("--output-dir", help="Chỉ dùng khi có một --run-dir; mặc định <run>/analysis/routing_<split>.")
    parser.add_argument("--table", help="CSV một dòng mỗi run (ví dụ tổng hợp nhiều seed).")
    parser.add_argument("--no-text", action="store_true", help="Không ghi văn bản giải mã vào per_example.csv.")
    args = parser.parse_args(argv)
    if args.output_dir and len(args.run_dir) > 1:
        parser.error("--output-dir chỉ dùng với một --run-dir")
    rows = []
    for run_dir in args.run_dir:
        summary, out = analyze_run(run_dir, args.split, args.output_dir, include_text=not args.no_text)
        a = summary["association"]
        print(f"{summary['run_id']}: macro F1 {summary['classification']['macro_f1']:.4f} | "
              f"load {[round(x, 3) for x in summary['load']['fractions']]} | "
              f"NMI(expert,label) {a['nmi_top1_vs_label']:.3f} | -> {out}")
        rows.append(table_row(summary))
    if args.table:
        path = Path(args.table)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=TABLE_COLUMNS)
            writer.writeheader()
            writer.writerows(rows)
        print(f"Bảng tổng hợp: {path}")


if __name__ == "__main__":
    main()
