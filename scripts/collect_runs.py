"""Gom run directory và tracker từ output của nhiều tài khoản/phiên Kaggle (D028).

Usage:
    python scripts/collect_runs.py --source downloads/kaggle-a --source downloads/kaggle-b --dest runs

Mỗi source là thư mục output đã tải về; script tìm mọi ``*/manifest.json`` bên dưới
và mọi ``experiment_tracker.csv``. Chỉ nhận run ``profile=full``; smoke bị bỏ qua.
Run đã có ở dest với cùng experiment/config fingerprint thì bỏ qua; khác nội dung thì
báo xung đột ID và không ghi đè. Tracker được gộp theo run_id: chỉ cập nhật dòng
full đã chạy; dòng đích đã kết thúc thì chỉ điền ô còn trống, không sửa giá trị có sẵn. Mặc định không chép checkpoint
(``--with-checkpoints`` để chép).
"""
import argparse
import csv
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.utils.artifacts import FIELDS, TRACKER, tracker_rows

FINAL_STATES = {"completed", "failed", "invalid", "anomaly", "reproduced", "final"}


def find_runs(source):
    for manifest_path in sorted(Path(source).rglob("manifest.json")):
        if manifest_path.parent.name.startswith("run-"):
            yield manifest_path.parent, json.loads(manifest_path.read_text(encoding="utf-8"))


def copy_run(run_dir, manifest, dest, with_checkpoints):
    target = Path(dest) / run_dir.name
    if target.exists():
        existing = json.loads((target / "manifest.json").read_text(encoding="utf-8"))
        same = all(existing.get(key) == manifest.get(key)
                   for key in ("run_id", "experiment_id", "config_fingerprint", "seed", "started_at"))
        if not same:
            raise ValueError(f"Run ID collision: {target} differs from {run_dir}")
        return "exists"
    ignore = None if with_checkpoints else shutil.ignore_patterns("*.safetensors")
    shutil.copytree(run_dir, target, ignore=ignore)
    return "copied"


def merge_tracker(source_csvs, tracker):
    incoming = {}
    for path in source_csvs:
        with Path(path).open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                if row.get("profile") == "full" and row.get("status") in FINAL_STATES:
                    incoming[row["run_id"]] = row
    updated = 0
    with tracker_rows(tracker) as rows:
        by_id = {row["run_id"]: row for row in rows}
        for run_id, row in incoming.items():
            values = {key: row.get(key, "") for key in FIELDS}
            if run_id in by_id:
                current = by_id[run_id]
                if current["status"] in FINAL_STATES and current.get("experiment_id") != values["experiment_id"]:
                    raise ValueError(f"Tracker collision for {run_id}")
                finished = current["status"] in FINAL_STATES
                current.update({k: v for k, v in values.items()
                                if v not in ("", None) and not (finished and current.get(k))})
            else:
                rows.append(values)
            updated += 1
    return updated


def main(argv=None):
    parser = argparse.ArgumentParser(description="Collect full runs and tracker rows from downloaded outputs.")
    parser.add_argument("--source", action="append", required=True)
    parser.add_argument("--dest", default="runs")
    parser.add_argument("--tracker", default=str(TRACKER))
    parser.add_argument("--with-checkpoints", action="store_true")
    args = parser.parse_args(argv)
    dest = Path(args.dest)
    dest.mkdir(parents=True, exist_ok=True)
    counts = {"copied": 0, "exists": 0, "skipped_smoke": 0}
    tracker_files = []
    for source in args.source:
        tracker_files += sorted(Path(source).rglob("experiment_tracker.csv"))
        for run_dir, manifest in find_runs(source):
            if manifest.get("profile") != "full":
                counts["skipped_smoke"] += 1
                continue
            counts[copy_run(run_dir, manifest, dest, args.with_checkpoints)] += 1
    updated = merge_tracker(tracker_files, Path(args.tracker))
    print(f"Runs: {counts}; tracker rows merged: {updated} from {len(tracker_files)} file(s)")


if __name__ == "__main__":
    main()
