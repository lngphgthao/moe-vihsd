"""Chạy các lane của một tài khoản Kaggle: mỗi lane một GPU, đồng thời.

Usage:
    python scripts/run_lanes.py --account A --mode smoke
    python scripts/run_lanes.py --account A --mode full
    python scripts/run_lanes.py --lanes b1 --mode full   # chạy lại một lane cụ thể
    python scripts/run_lanes.py --group-set d029 --account A --mode full   # sweep LR head (D029)

Mỗi lane là ``configs/groups/<group-set>/<lane>.yaml`` (mặc định ``d028``). Trước khi train, script
tải sẵn backbone (dừng ngay nếu thiếu quyền truy cập) và tạo hoặc kiểm tra dữ liệu tiếng Anh theo
manifest; các lane sau đó đọc model từ cache, không gọi Hugging Face Hub. Smoke ghi vào ``$RUNS_DIR_smoke``,
tắt W&B và tự cấp ID mới; full dùng ID trong group, chạy test sau mỗi run,
và tiếp tục các entry độc lập khi một run lỗi. Mỗi lane có log riêng.
"""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.utils import load_config

GROUP_ROOT = ROOT / "configs/groups"
DEFAULT_GROUP_SET = "d028"
PREPARED = {"mnli", "anli", "sst2"}
# Weights của framework khác, pipeline PyTorch không đọc.
UNUSED_WEIGHTS = ["*.h5", "*.msgpack", "*.ot", "*.onnx", "*.tflite"]
BENCH_TRAIN_SAMPLES = 3200
BENCH_EVAL_SAMPLES = 512
# Kaggle cắt session ở 12 giờ; chừa thời gian cài đặt, test cuối, aggregate và lưu output.
DEFAULT_BUDGET_HOURS = 11.5


def lane_dir(group_set=DEFAULT_GROUP_SET):
    path = GROUP_ROOT / group_set
    if not path.is_dir():
        raise ValueError(f"Unknown group set {group_set!r}: {path} is missing")
    return path


def account_lanes(account, group_set=DEFAULT_GROUP_SET):
    directory = lane_dir(group_set)
    lanes = sorted(path.stem for path in directory.glob(f"{account.lower()}[0-9].yaml"))
    if not lanes:
        raise ValueError(f"No lanes for account {account!r} in {directory}")
    return lanes


def lane_datasets(lanes, group_set=DEFAULT_GROUP_SET):
    datasets = set()
    for lane in lanes:
        group_path = lane_dir(group_set) / f"{lane}.yaml"
        for entry in load_config(group_path)["runs"]:
            config = load_config((group_path.parent / entry["config"]).resolve())
            datasets.add(config["dataset"]["id"])
    return sorted(datasets)


def lane_backbones(lanes, group_set=DEFAULT_GROUP_SET):
    """Các cặp (repo, revision) mà model và tokenizer của lane cần."""
    backbones = set()
    for lane in lanes:
        group_path = lane_dir(group_set) / f"{lane}.yaml"
        for entry in load_config(group_path)["runs"]:
            config = load_config((group_path.parent / entry["config"]).resolve())
            model, revision = config["model"], config["model"].get("revision")
            backbones |= {(model["backbone"], revision),
                          (model["backbone"], config["dataset"].get("tokenizer_revision") or revision)}
    return sorted(backbones, key=str)


def lane_command(lane, mode, group_set=DEFAULT_GROUP_SET):
    command = [sys.executable, "scripts/run_group.py", "--group-config", str(lane_dir(group_set) / f"{lane}.yaml")]
    if mode == "smoke":
        return command + ["--smoke-test", "--auto-run-ids", "--set", "logging.use_wandb=false"]
    if mode == "bench":
        # Profile smoke (không bao giờ được collect) nhưng đủ batch để đo tốc độ thật;
        # scripts/estimate_lanes.py ngoại suy ra giờ của full lane.
        return command + ["--smoke-test", "--auto-run-ids", "--no-evaluate-test", "--continue-on-error",
                          "--set", "logging.use_wandb=false",
                          "--set", f"training.smoke.max_train_samples={BENCH_TRAIN_SAMPLES}",
                          "--set", f"training.smoke.max_eval_samples={BENCH_EVAL_SAMPLES}"]
    return command + ["--no-smoke-test", "--continue-on-error"]


def prepare_models(backbones):
    """Tải trước khi chiếm GPU: thiếu HF_TOKEN hoặc quyền truy cập thì lỗi ngay ở đây."""
    from huggingface_hub import snapshot_download
    for name, revision in backbones:
        print(f"Downloading or checking {name}@{revision or 'main'}", flush=True)
        snapshot_download(name, revision=revision, ignore_patterns=UNUSED_WEIGHTS)


def prepare_data(datasets):
    for name in datasets:
        if name in PREPARED:
            subprocess.run([sys.executable, "scripts/prepare_english_data.py", "--dataset", name,
                            "--skip-length-stats"], cwd=ROOT, check=True)
        elif not (ROOT / "data/processed" / f"{name}_segmented").is_dir():
            raise FileNotFoundError(f"data/processed/{name}_segmented is missing; restore it before running")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run lanes concurrently, one GPU per lane.")
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--account", help="A, B, C or D")
    target.add_argument("--lanes", nargs="+", help="Explicit lane names, e.g. a0 b1")
    parser.add_argument("--group-set", default=DEFAULT_GROUP_SET,
                        help="Thư mục con của configs/groups chứa lane, ví dụ d028 hoặc d029")
    parser.add_argument("--mode", choices=["smoke", "bench", "full"], required=True)
    parser.add_argument("--budget-hours", type=float, default=DEFAULT_BUDGET_HOURS,
                        help="Full: run đang chạy dừng có kiểm soát sau chừng này giờ kể từ lúc gọi script")
    parser.add_argument("--gpus", type=int, default=None, help="Default: visible CUDA device count")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without running")
    args = parser.parse_args(argv)
    started = time.time()

    group_set = args.group_set
    lanes = args.lanes or account_lanes(args.account, group_set)
    for lane in lanes:
        if not (lane_dir(group_set) / f"{lane}.yaml").is_file():
            raise ValueError(f"Unknown lane {lane!r}")
    runs_dir = Path(os.environ.get("RUNS_DIR", ROOT / "runs"))
    if args.mode != "full":
        runs_dir = runs_dir.with_name(f"{runs_dir.name}_{args.mode}")
    gpus = args.gpus
    if gpus is None:
        import torch
        gpus = torch.cuda.device_count()
    datasets = lane_datasets(lanes, group_set)
    print(f"Group set {group_set}; lanes {lanes}; datasets {datasets}; RUNS_DIR={runs_dir}; GPUs={gpus}")
    if args.dry_run:
        for lane in lanes:
            print(lane, " ".join(lane_command(lane, args.mode, group_set)))
        return 0
    prepare_models(lane_backbones(lanes, group_set))
    prepare_data(datasets)
    runs_dir.mkdir(parents=True, exist_ok=True)

    # Lane i chạy trên GPU i % gpus; khi ít GPU hơn lane, các lane cùng GPU chạy nối tiếp.
    slots = max(gpus, 1)
    statuses = {}

    def run_slot(slot, queue):
        env = {**os.environ, "RUNS_DIR": str(runs_dir), "PYTHONUNBUFFERED": "1",
               "HF_HUB_OFFLINE": "1"}
        if args.mode == "full":
            # engine dừng run đang chạy tại deadline; run_group không bắt đầu run mới khi sắp hết giờ.
            env["TRAIN_DEADLINE_UNIX"] = str(started + args.budget_hours * 3600)
        if gpus:
            env["CUDA_VISIBLE_DEVICES"] = str(slot)
        for lane in queue:
            log = runs_dir / f"lane_{group_set}_{lane}.log"
            print(f"GPU slot {slot}: start {lane}; log {log}", flush=True)
            with log.open("a", encoding="utf-8") as stream:
                # Lane lỗi không chặn lane sau trên cùng GPU.
                statuses[lane] = subprocess.run(lane_command(lane, args.mode, group_set), cwd=ROOT, env=env,
                                                stdout=stream, stderr=subprocess.STDOUT).returncode
            print(f"GPU slot {slot}: {lane} exited {statuses[lane]}", flush=True)

    threads = [threading.Thread(target=run_slot, args=(slot, lanes[slot::slots]))
               for slot in range(slots) if lanes[slot::slots]]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    failed = {lane: statuses.get(lane, "no status") for lane in lanes if statuses.get(lane) != 0}
    for lane in lanes:
        print(f"lane {lane}: {'ok' if lane not in failed else f'FAILED ({failed[lane]})'}")
    if failed:
        print("Xem lane_<group-set>_<lane>.log và console.log của từng run; run thành công vẫn giữ artifact.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
