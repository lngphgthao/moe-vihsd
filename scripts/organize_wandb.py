"""Đổi tên, gán group và tag cho các run đã có trên W&B.

Run mới được train đặt nhãn ngay lúc tạo; script này chỉ cần cho run cũ hoặc khi đổi quy tắc đặt tên.

Tên và group suy ra từ config đã lưu trong từng run, nên chạy lại nhiều lần cho cùng kết quả.
Mặc định chỉ in bảng tên cũ -> tên mới (dry-run); thêm ``--apply`` mới ghi lên W&B.
``run_id`` local, URL và dữ liệu metric không đổi; tag có sẵn được giữ lại.

    python scripts/organize_wandb.py lngphthao-university-of-information-technology/cmoe_vihsd            # xem trước
    python scripts/organize_wandb.py lngphthao-university-of-information-technology/cmoe_vihsd --apply    # áp dụng
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.utils.wandb_labels import run_labels


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Rename, group and tag W&B runs from their stored config.")
    parser.add_argument("project", help="W&B project path: ENTITY/PROJECT")
    parser.add_argument("--run-id", action="append", help="Only this run ID; repeat for several")
    parser.add_argument("--apply", action="store_true", help="Write changes to W&B (default: dry-run)")
    args = parser.parse_args(argv)
    if args.project.count("/") != 1:
        parser.error("Use ENTITY/PROJECT")
    try:
        import wandb
    except ImportError:
        parser.error("Install wandb first: python -m pip install wandb")

    api = wandb.Api(timeout=60)
    runs = [api.run(f"{args.project}/{run_id}") for run_id in dict.fromkeys(args.run_id)] if args.run_id \
        else list(api.runs(args.project))
    changed = skipped = failures = 0
    for run in runs:
        config = dict(run.config or {})
        if not config.get("dataset") or not config.get("model"):
            print(f"SKIP {run.id}: no stored config ({run.name})")
            skipped += 1
            continue
        name, group, tags = run_labels(config)
        new_tags = sorted(set(run.tags or []) | set(tags))
        if (run.name, run.group, sorted(run.tags or [])) == (name, group, new_tags):
            continue
        print(f"{run.id}: {run.name!r} -> {name!r}\n    group: {group!r}")
        changed += 1
        if args.apply:
            try:
                run.name, run.group, run.tags = name, group, new_tags
                run.update()
            except Exception as error:
                failures += 1
                print(f"  FAILED {run.id}: {error}", file=sys.stderr)
    mode = "applied" if args.apply else "dry-run (use --apply to write)"
    print(f"{changed} run(s) to change, {skipped} skipped, {failures} failure(s) — {mode}.")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
