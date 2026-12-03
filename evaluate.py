"""Đánh giá test từ checkpoint đã lưu trong artifact của một run."""
import argparse
import csv
import json
from pathlib import Path
import torch
from safetensors.torch import load_file
from src.models.factory import build_model, model_inputs_from_batch
from src.training.engine import autocast, prepare_run_data, resolve_precision
from src.evaluation.metrics import compute_classification_metrics, compute_prediction_diagnostics
from src.utils import load_config, set_seed
from src.utils.artifacts import now, write_json


def evaluate_run(run_dir):
    run_dir = Path(run_dir)
    config = load_config(run_dir / "resolved_config.yaml")
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    if manifest["status"] != "completed" or config.get("profile") != "full":
        raise ValueError("Test evaluation requires a completed full run")
    output = run_dir / "evaluation"
    if (output / "test.json").exists():
        return json.loads((output / "test.json").read_text(encoding="utf-8"))
    set_seed(int(config["seed"]))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bundle = prepare_run_data(config, final=True)
    saved_labels = json.loads((run_dir / "labels.json").read_text(encoding="utf-8"))
    if saved_labels["label_names"] != bundle.label_names:
        raise ValueError("Dataset label mapping differs from the training run")
    saved_data = manifest.get("data_provenance")
    if saved_data and bundle.provenance != saved_data:
        raise ValueError("Dataset/tokenizer provenance differs from the training run")
    hf_config = json.loads((run_dir / "hf_config.json").read_text(encoding="utf-8"))
    model = build_model(config["model"], num_labels=bundle.num_labels, hf_config=hf_config).to(device)
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    checkpoint = run_dir / summary["checkpoint"]
    if not checkpoint.resolve().is_relative_to(run_dir.resolve()):
        raise ValueError("Checkpoint must be inside the selected run")
    model.load_state_dict(load_file(str(checkpoint), device=str(device)))
    model.eval()
    # Cùng precision với lúc chọn checkpoint trên validation.
    precision = resolve_precision(config["training"], device)
    labels, predictions, probabilities = [], [], []
    loss_sum = 0.0
    with torch.no_grad():
        for batch in bundle.loaders["test"]:
            actual = batch["labels"].to(device)
            with autocast(device, precision):
                logits, _ = model(**model_inputs_from_batch(batch, device))
            logits = logits.float()
            loss_sum += float(torch.nn.functional.cross_entropy(logits, actual, reduction="sum"))
            labels.extend(actual.cpu().tolist())
            predictions.extend(logits.argmax(-1).cpu().tolist())
            probabilities.extend(logits.softmax(-1).cpu().tolist())
    metrics = compute_classification_metrics(labels, predictions, bundle.label_names)
    diagnostics = compute_prediction_diagnostics(labels, predictions, bundle.label_names)
    result = {"split": "test", "checkpoint": summary["checkpoint"], "evaluated_at": now(),
              "run_id": manifest["run_id"], "seed": config["seed"], "precision": precision or "fp32",
              "loss": loss_sum / len(labels), **metrics, **diagnostics}
    output.mkdir(exist_ok=True)
    write_json(output / "test.json", result)
    write_json(output / "predictions.json", {"split": "test", "checkpoint": summary["checkpoint"],
               "label_names": bundle.label_names, "predictions": [
                   {"label": y, "prediction": p, "probabilities": probs}
                   for y, p, probs in zip(labels, predictions, probabilities)]})
    with (output / "confusion_matrix.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["actual/predicted", *bundle.label_names])
        writer.writerows(zip(bundle.label_names, diagnostics["confusion_matrix"]))
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description="Evaluate a completed run using its saved checkpoint.")
    parser.add_argument("--run-dir", required=True)
    args = parser.parse_args(argv)
    result = evaluate_run(args.run_dir)
    print(f"Test macro F1: {result['macro_f1']:.6f}")


if __name__ == "__main__":
    main()
