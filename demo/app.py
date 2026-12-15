"""Demo Gradio: phân loại bình luận ViHSD bằng PhoBERT + đầu MoE.

Chạy từ thư mục gốc của repo:
    python demo/app.py --run-dir runs/run-595 --baseline-run-dir runs/run-430
    python demo/app.py --run-dir runs/run-595 --check   # đối chiếu macro-F1 validation
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.models.factory import build_model, model_inputs_from_batch  # noqa: E402
from src.utils import load_config  # noqa: E402

LABEL_TEXT = {
    "CLEAN": "CLEAN (bình thường)",
    "OFFENSIVE": "OFFENSIVE (xúc phạm)",
    "HATE": "HATE (thù ghét)",
}


class Classifier:
    """Nạp mô hình từ thư mục của một run đã huấn luyện (cùng cách với evaluate.py)."""

    def __init__(self, run_dir, device, tokenizer_override=None):
        run_dir = Path(run_dir)
        needed = ["resolved_config.yaml", "hf_config.json", "labels.json", "summary.json"]
        missing = [name for name in needed if not (run_dir / name).is_file()]
        if missing:
            raise SystemExit(f"Thiếu file trong {run_dir}: {', '.join(missing)}")
        self.summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
        checkpoint = run_dir / self.summary["checkpoint"]
        if not checkpoint.is_file():
            raise SystemExit(f"Không tìm thấy checkpoint: {checkpoint}")
        self.config = load_config(run_dir / "resolved_config.yaml")
        self.label_names = json.loads((run_dir / "labels.json").read_text(encoding="utf-8"))["label_names"]
        hf_config = json.loads((run_dir / "hf_config.json").read_text(encoding="utf-8"))
        model_config = self.config["model"]
        self.device = device
        self.model = build_model(model_config, num_labels=len(self.label_names), hf_config=hf_config)
        self.model.load_state_dict(load_file(str(checkpoint), device="cpu"))
        self.model.to(device).eval()
        revision = self.config["dataset"].get("tokenizer_revision") or model_config.get("revision")
        if tokenizer_override:
            self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_override)
        else:
            self.tokenizer = AutoTokenizer.from_pretrained(model_config["backbone"], revision=revision)
        self.max_length = int(self.config["dataset"]["max_length"])
        self.is_moe = model_config["head"]["type"] == "moe"

    @torch.no_grad()
    def predict(self, texts):
        """``texts`` phải được tách từ trước. Trả về (xác suất [B, C], aux của router)."""
        batch = self.tokenizer(texts, truncation=True, padding=True,
                               max_length=self.max_length, return_tensors="pt")
        logits, aux = self.model(**model_inputs_from_batch(batch, self.device))
        return logits.float().softmax(-1).cpu(), aux


def make_segmenter(vncorenlp_dir):
    """Tách từ giống hệt lúc tiền xử lý dữ liệu huấn luyện."""
    from vncorenlp import VnCoreNLP
    from scripts.preprocess_vihsd import segment_text

    jar = Path(vncorenlp_dir) / "VnCoreNLP-1.2.jar"
    if not jar.is_file():
        raise SystemExit(f"Không tìm thấy {jar}")
    rdr = VnCoreNLP(str(jar.resolve()), annotators="wseg", max_heap_size="-Xmx2g")
    return lambda text: segment_text(rdr, text)


def analyze(text, moe, baseline, segment):
    """Trả về (xác suất MoE, bảng expert, xác suất đầu gốc, văn bản đã tách từ)."""
    text = (text or "").strip()
    if not text:
        return None, [], None, ""
    segmented = segment(text)
    probabilities, aux = moe.predict([segmented])
    scores = {LABEL_TEXT.get(n, n): float(p) for n, p in zip(moe.label_names, probabilities[0])}
    router = aux["probabilities"][0].float().cpu()
    gates = aux["gates"][0].float().cpu()
    active = aux["active_mask"][0].cpu()
    rows = [[f"Expert {i + 1}", f"{router[i]:.1%}", "Có" if active[i] else "Không",
             f"{gates[i]:.1%}" if active[i] else "0%"] for i in range(len(router))]
    base_scores = None
    if baseline is not None:
        base_probabilities, _ = baseline.predict([segmented])
        base_scores = {LABEL_TEXT.get(n, n): float(p)
                       for n, p in zip(baseline.label_names, base_probabilities[0])}
    tokens = len(moe.tokenizer(segmented)["input_ids"])
    note = segmented
    if tokens > moe.max_length:
        note += f"\n(Câu dài {tokens} token, đã cắt còn {moe.max_length}.)"
    return scores, rows, base_scores, note


def build_ui(moe, baseline, segment):
    import gradio as gr

    with gr.Blocks(title="Demo MoE - ViHSD") as demo:
        gr.Markdown(
            "# Phân loại bình luận tiếng Việt (ViHSD)\n"
            "PhoBERT với đầu phân lớp Mixture-of-Experts (4 expert, router top-2). "
            "Demo minh họa cho khóa luận, **không** phải công cụ kiểm duyệt; dự đoán có thể sai."
        )
        with gr.Row():
            with gr.Column():
                text = gr.Textbox(label="Bình luận", lines=4, placeholder="Nhập một bình luận...")
                button = gr.Button("Phân loại", variant="primary")
                gr.Examples(
                    ["Bài viết hay quá, cảm ơn bạn đã chia sẻ.",
                     "Nói chuyện ngu như vậy mà cũng nói được."],
                    inputs=text, label="Ví dụ")
                segmented = gr.Textbox(label="Sau khi tách từ (đầu vào của mô hình)", interactive=False)
            with gr.Column():
                moe_label = gr.Label(label="Đầu MoE", num_top_classes=3)
                base_label = gr.Label(label="Đầu gốc (đối chiếu)", num_top_classes=3,
                                      visible=baseline is not None)
                experts = gr.Dataframe(
                    headers=["Expert", "Điểm router (softmax)", "Được chọn", "Trọng số khi kết hợp"],
                    label="Định tuyến của câu này", interactive=False)
        gr.Markdown(
            "Số thứ tự expert không mang ý nghĩa ngữ nghĩa. Trong thực nghiệm, expert không chuyên biệt "
            "rõ theo lớp, nên không diễn giải một expert là \"chuyên\" một loại nhãn."
        )
        outputs = [moe_label, experts, base_label, segmented]
        run = lambda value: analyze(value, moe, baseline, segment)
        button.click(run, inputs=text, outputs=outputs)
        text.submit(run, inputs=text, outputs=outputs)
    return demo


def check(model, data_dir):
    """Chạy lại tập validation để chắc checkpoint và tokenizer được nạp đúng."""
    from datasets import load_from_disk
    from sklearn.metrics import f1_score

    split = load_from_disk(data_dir)["validation"]
    split = split.filter(lambda row: row["free_text"] is not None)
    texts, labels, predictions = split["free_text"], split["label_id"], []
    texts = list(texts)
    for start in range(0, len(texts), 32):
        probabilities, _ = model.predict(texts[start:start + 32])
        predictions.extend(probabilities.argmax(-1).tolist())
        print(f"\r{len(predictions)}/{len(texts)}", end="", flush=True)
    score = f1_score(list(labels), predictions, average="macro")
    saved = model.summary["validation"]["macro_f1"]
    print(f"\nMacro-F1 validation: {score:.4f} (lúc huấn luyện: {saved:.4f})")
    if abs(score - saved) > 0.005:
        raise SystemExit("Lệch quá 0,5 điểm: kiểm tra lại checkpoint, tokenizer hoặc dữ liệu.")
    print("Khớp.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-dir", default=str(ROOT / "runs" / "run-595"))
    parser.add_argument("--baseline-run-dir", help="Run của đầu gốc để hiển thị đối chiếu (tùy chọn)")
    parser.add_argument("--vncorenlp-dir", default=str(ROOT / "vncorenlp"))
    parser.add_argument("--data-dir", default=str(ROOT / "data" / "processed" / "vihsd_segmented"))
    parser.add_argument("--tokenizer", help="Thư mục tokenizer cục bộ (khi không có mạng)")
    parser.add_argument("--check", action="store_true", help="Chỉ đối chiếu macro-F1 validation rồi thoát")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true", help="Tạo link công khai tạm thời (dùng trên Colab)")
    args = parser.parse_args(argv)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    moe = Classifier(args.run_dir, device, args.tokenizer)
    if not moe.is_moe:
        raise SystemExit("--run-dir phải là run của đầu MoE")
    if args.check:
        check(moe, args.data_dir)
        return
    baseline = None
    if args.baseline_run_dir:
        baseline = Classifier(args.baseline_run_dir, device, args.tokenizer)
    segment = make_segmenter(args.vncorenlp_dir)
    build_ui(moe, baseline, segment).launch(server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
