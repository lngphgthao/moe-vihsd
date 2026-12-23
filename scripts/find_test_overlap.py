"""Tìm mẫu test có văn bản trùng với train sau chuẩn hóa (NFC, chữ thường, "_" thành khoảng trắng, gộp khoảng trắng).

Ghi JSON gồm chỉ số mẫu test bị trùng, dùng cho ``analyze_paired.py --exclude-test-indices``. Chỉ đọc dữ liệu.

    python scripts/find_test_overlap.py --data data/processed/vihsd_segmented --columns free_text --output runs/analysis/vihsd_overlap.json
"""
import argparse
import json
from pathlib import Path
import unicodedata


def normalize(text):
    return " ".join(unicodedata.normalize("NFC", str(text)).lower().replace("_", " ").split())


def overlap(train_rows, test_rows, columns):
    def key(row):
        return tuple(normalize(row[column]) for column in columns)
    seen = {key(row) for row in train_rows}
    return [index for index, row in enumerate(test_rows) if key(row) in seen]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", required=True)
    parser.add_argument("--columns", nargs="+", required=True)
    parser.add_argument("--label-column", default="label_id")
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    from datasets import load_from_disk
    data = load_from_disk(args.data)
    indices = overlap(data["train"], data["test"], args.columns)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"data": args.data, "columns": args.columns, "n_test": len(data["test"]),
                                  "indices": indices, "labels": list(data["test"][args.label_column])}), encoding="utf-8")
    print(f"{len(indices)}/{len(data['test'])} mẫu test trùng với train")


if __name__ == "__main__":
    main()
