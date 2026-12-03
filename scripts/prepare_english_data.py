"""Chuẩn bị DatasetDict local cho MNLI, ANLI, SST-2 (D028) và kiểm tra theo manifest.

Usage:
    python scripts/prepare_english_data.py --dataset mnli

Split (test GLUE không có nhãn nên không dùng):
- mnli: validation = 10k mẫu tách stratified từ train (seed 42); test = validation_matched;
        test_mismatched = validation_mismatched (kiểm tra ngoài phân phối, tùy chọn).
- sst2: validation = 2k mẫu tách stratified từ train (seed 42); test = validation GLUE.
- anli: gộp R1+R2+R3: train_r*, dev_r* -> validation, test_r* -> test; cột ``round``.

Thư mục đã tồn tại thì chỉ kiểm tra content hash với manifest, không ghi đè.
Tạo mới khi đã có manifest trong Git thì phải khớp hash; chưa có thì ghi manifest.
Hash tính trên nội dung từng dòng (text, label), không phụ thuộc byte của file Arrow.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

import yaml

ROOT = Path(__file__).resolve().parents[1]
GLUE_REVISION = "bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c"
ANLI_REVISION = "8e4813d81f46d313dac7892e1c28076917cfcdf9"
ROBERTA_REVISION = "e2da8e2f811d1448a5b465c236feacd80ffbac7b"
HOLDOUT_SEED = 42

SPECS = {
    "mnli": {"source": "nyu-mll/glue", "config": "mnli", "revision": GLUE_REVISION,
             "text_columns": ["premise", "hypothesis"], "holdout": 10000,
             "test": "validation_matched", "extra": {"test_mismatched": "validation_mismatched"},
             "max_length": 128},
    "sst2": {"source": "nyu-mll/glue", "config": "sst2", "revision": GLUE_REVISION,
             "text_columns": ["sentence"], "holdout": 2000, "test": "validation", "extra": {},
             "max_length": 64},
    "anli": {"source": "facebook/anli", "config": None, "revision": ANLI_REVISION,
             "text_columns": ["premise", "hypothesis"], "rounds": ["r1", "r2", "r3"],
             "max_length": 256},
}


def default_output(name):
    return ROOT / "data/processed" / name


def manifest_path(name):
    return ROOT / "data/manifests" / f"{name}.yaml"


def content_sha256(split, columns):
    digest = hashlib.sha256()
    for batch in split.select_columns(columns).iter(batch_size=10000):
        digest.update(json.dumps(batch, ensure_ascii=False, sort_keys=True).encode("utf-8"))
    return digest.hexdigest()


def build(name):
    from datasets import ClassLabel, DatasetDict, concatenate_datasets, load_dataset

    spec = SPECS[name]
    kwargs = {"revision": spec["revision"]}
    if spec["config"]:
        kwargs["name"] = spec["config"]
    raw = load_dataset(spec["source"], **kwargs)
    keep = spec["text_columns"] + ["label"]
    if name == "anli":
        def merged(prefix):
            parts = []
            for round_name in spec["rounds"]:
                part = raw[f"{prefix}_{round_name}"].select_columns(["uid"] + keep)
                parts.append(part.add_column("round", [round_name] * len(part)))
            return concatenate_datasets(parts)
        dataset = DatasetDict(train=merged("train"), validation=merged("dev"), test=merged("test"))
        derivation = {"train": "concat train_r1,train_r2,train_r3",
                      "validation": "concat dev_r1,dev_r2,dev_r3",
                      "test": "concat test_r1,test_r2,test_r3"}
    else:
        train = raw["train"].select_columns(["idx"] + keep)
        if not isinstance(train.features["label"], ClassLabel):
            raise ValueError("Expected ClassLabel labels for stratified holdout")
        split = train.train_test_split(test_size=spec["holdout"], seed=HOLDOUT_SEED,
                                       stratify_by_column="label")
        dataset = DatasetDict(train=split["train"], validation=split["test"],
                              test=raw[spec["test"]].select_columns(["idx"] + keep))
        derivation = {"train": f"train minus {spec['holdout']} stratified holdout (seed {HOLDOUT_SEED})",
                      "validation": f"{spec['holdout']} stratified holdout from train (seed {HOLDOUT_SEED})",
                      "test": spec["test"]}
        for target, source in spec["extra"].items():
            dataset[target] = raw[source].select_columns(["idx"] + keep)
            derivation[target] = source
    for split_name, split in dataset.items():
        if min(split["label"]) < 0:
            raise ValueError(f"Unlabeled examples in {split_name}")
    return dataset, derivation


def length_stats(dataset, name):
    """Độ dài token RoBERTa và tỉ lệ bị cắt tại max_length dự kiến."""
    from transformers import AutoTokenizer

    spec = SPECS[name]
    tokenizer = AutoTokenizer.from_pretrained("FacebookAI/roberta-base", revision=ROBERTA_REVISION)
    stats = {}
    for split_name, split in dataset.items():
        columns = [split[column] for column in spec["text_columns"]]
        encoded = tokenizer(*columns, truncation=False)["input_ids"]
        lengths = sorted(len(ids) for ids in encoded)
        stats[split_name] = {
            "mean": round(sum(lengths) / len(lengths), 2),
            "p95": lengths[int(0.95 * (len(lengths) - 1))],
            "max": lengths[-1],
            "truncated_fraction": round(sum(n > spec["max_length"] for n in lengths) / len(lengths), 5),
        }
    return {"tokenizer": "FacebookAI/roberta-base", "tokenizer_revision": ROBERTA_REVISION,
            "max_length": spec["max_length"], "splits": stats}


def describe(dataset, name):
    spec = SPECS[name]
    columns = spec["text_columns"] + ["label"]
    return {
        "splits": {split_name: len(split) for split_name, split in dataset.items()},
        "content_sha256": {split_name: content_sha256(split, columns)
                           for split_name, split in dataset.items()},
        "labels": dataset["train"].features["label"].names,
    }


def verify(found, expected):
    for key in ("splits", "content_sha256", "labels"):
        if found[key] != expected[key]:
            raise ValueError(f"Dataset {key} differs from manifest:\n found={found[key]}\n expected={expected[key]}")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Prepare or verify MNLI/ANLI/SST-2 DatasetDicts (D028).")
    parser.add_argument("--dataset", required=True, choices=sorted(SPECS))
    parser.add_argument("--output-dir", help="Default: data/processed/<dataset>")
    parser.add_argument("--skip-length-stats", action="store_true")
    args = parser.parse_args(argv)
    from datasets import load_from_disk

    output = Path(args.output_dir) if args.output_dir else default_output(args.dataset)
    manifest_file = manifest_path(args.dataset)
    manifest = yaml.safe_load(manifest_file.read_text(encoding="utf-8")) if manifest_file.exists() else None
    if output.exists():
        if manifest is None:
            raise SystemExit(f"{output} exists but {manifest_file} is missing; refusing to guess provenance")
        verify(describe(load_from_disk(str(output)), args.dataset), manifest)
        print(f"Verified existing {output} against {manifest_file}")
        return
    dataset, derivation = build(args.dataset)
    found = describe(dataset, args.dataset)
    if manifest is not None:
        verify(found, manifest)
    dataset.save_to_disk(str(output))
    print(f"Saved {args.dataset} to {output}: {found['splits']}")
    if manifest is not None:
        print(f"Content matches {manifest_file}")
        return
    import datasets
    spec = SPECS[args.dataset]
    record = {
        "dataset": args.dataset,
        "decision": "D028",
        "source": {"name": spec["source"], "config": spec["config"], "revision": spec["revision"]},
        "derivation": derivation,
        "schema": {"input_mode": "nli" if len(spec["text_columns"]) == 2 else "single",
                   "text_columns": spec["text_columns"], "label_column": "label"},
        **found,
        "content_hash": "sha256 over JSON batches (10k rows) of text columns + label, in split order",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "created_with": {"datasets": datasets.__version__, "python": sys.version.split()[0]},
        "local_path": f"data/processed/{args.dataset}",
    }
    if not args.skip_length_stats:
        record["token_lengths"] = length_stats(dataset, args.dataset)
    manifest_file.write_text(yaml.safe_dump(record, sort_keys=False, allow_unicode=True), encoding="utf-8")
    print(f"Wrote {manifest_file}")


if __name__ == "__main__":
    main()
