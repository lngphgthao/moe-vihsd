"""Chẩn đoán theo example và class, chỉ dành cho classification head."""
from collections import defaultdict
import torch
from src.models.factory import model_inputs_from_batch
from src.evaluation.metrics import compute_prediction_diagnostics


def collect_model_diagnostics(model, loader, device, label_names):
    model.eval()
    records = defaultdict(lambda: {"example_count": 0, "probability_sum": None, "assignment_counts": None,
                                   "entropy_sum": 0.0, "entropy_count": 0, "active_sum": 0.0, "zero_active": 0})
    classification = {}
    actual, predicted = [], []
    with torch.no_grad():
        for batch in loader:
            logits, aux = model(**model_inputs_from_batch(batch, device))
            labels = batch["labels"].to(device)
            actual.extend(labels.cpu().tolist())
            predicted.extend(logits.argmax(-1).cpu().tolist())
            class_probs = logits.softmax(-1)
            for class_id in labels.unique().tolist():
                mask = labels == class_id
                name = label_names[class_id]
                values = {"logits": logits[mask].sum(0).cpu(), "probabilities": class_probs[mask].sum(0).cpu()}
                if name not in classification:
                    classification[name] = {"example_count": 0, "logits": torch.zeros_like(values["logits"]),
                                            "probabilities": torch.zeros_like(values["probabilities"])}
                classification[name]["example_count"] += int(mask.sum())
                for key, value in values.items():
                    classification[name][key] += value
            probabilities = aux.get("probabilities")
            indices = aux.get("top_indices")
            active = aux.get("active_mask")
            if probabilities is None or (indices is None and active is None):
                continue
            labels = batch["labels"].to(device)
            for class_id in labels.unique().tolist():
                mask = labels == class_id
                probs = probabilities[mask].detach().float().cpu()
                record = records[label_names[class_id]]
                if active is not None:
                    # Dạng dày [B, E] (D035): dùng được cho cả top-k và ReLU (số expert thay đổi).
                    class_active = active[mask].detach().cpu()
                    counts = class_active.sum(0).long()
                    routed = class_active.any(-1)
                    record["active_sum"] += float(class_active.sum())
                    record["zero_active"] += int((~routed).sum())
                else:
                    counts = torch.bincount(indices[mask].reshape(-1).cpu(), minlength=probs.shape[-1])
                    routed = torch.ones(probs.shape[0], dtype=torch.bool)
                    record["active_sum"] += float(indices.shape[-1] * probs.shape[0])
                record["example_count"] += int(mask.sum())
                # Entropy chỉ tính trên example có ít nhất một expert (hàng gate toàn 0 không có phân phối).
                record["entropy_sum"] += float(-(probs[routed] * probs[routed].clamp_min(1e-9).log()).sum())
                record["entropy_count"] += int(routed.sum())
                for key, value in (("probability_sum", probs.sum(0)), ("assignment_counts", counts)):
                    record[key] = value if record[key] is None else record[key] + value
    result = {"scope": "example", "by_class": {}, "logits_by_true_class": {},
              "probabilities_by_true_class": {},
              "prediction_diagnostics": compute_prediction_diagnostics(actual, predicted, label_names)}
    for name, record in classification.items():
        result["logits_by_true_class"][name] = (record["logits"] / record["example_count"]).tolist()
        result["probabilities_by_true_class"][name] = (record["probabilities"] / record["example_count"]).tolist()
    for name, record in records.items():
        count = record["example_count"]
        assignments = record["assignment_counts"]
        result["by_class"][name] = {
            "example_count": count,
            "routing_entropy": record["entropy_sum"] / max(record["entropy_count"], 1),
            "mean_probabilities": (record["probability_sum"] / count).tolist(),
            "assignment_counts": assignments.tolist(),
            "expert_load_fractions": (assignments / assignments.sum().clamp_min(1)).tolist(),
            "active_experts_mean": record["active_sum"] / count,
            "zero_active_fraction": record["zero_active"] / count}
    return result
