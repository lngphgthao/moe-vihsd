"""Chạy group experiment; CSV tracker chỉ dùng khi bật rõ ràng.

Entry có thể đặt ``name`` và ``init_from: <name>``: entry sau được khởi tạo từ
best checkpoint của entry trước trong cùng lần gọi (MoE 2 giai đoạn, D028).
``evaluate_test: true`` trong group hoặc ``--evaluate-test`` chạy test ngay sau
mỗi full run hoàn thành; test chỉ để báo cáo, không dùng chọn cấu hình.
``keep_checkpoints: false`` trong group xóa best checkpoint sau khi đã có kết quả test (D049);
run smoke/bench không chấm test nên xóa ngay sau khi train xong.
"""
import argparse
import json
import os
import time
import re
from pathlib import Path
import sys
import yaml
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.utils import apply_overrides, load_config
from src.utils.artifacts import TRACKER, reserve_run, update_tracker


def _override_args(overrides):
    return [f"{key}={yaml.safe_dump(value, default_flow_style=True).removesuffix('...\n').strip()}"
            for key, value in overrides.items()]


# Không bắt đầu run mới khi còn ít hơn chừng này trước deadline phiên (run_lanes đặt).
MIN_SECONDS_TO_START = 15 * 60


def deadline_passed():
    value = os.environ.get("TRAIN_DEADLINE_UNIX")
    return bool(value) and time.time() > float(value) - MIN_SECONDS_TO_START


def stage_checkpoint(run_dir, experiment_id):
    """Best checkpoint của stage trước; kiểm tra manifest thay vì tin tên thư mục."""
    run_dir = Path(run_dir)
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("status") != "completed":
        raise ValueError(f"init_from run is not completed: {run_dir}")
    if manifest.get("experiment_id") != experiment_id:
        raise ValueError(f"init_from run {run_dir} has experiment {manifest.get('experiment_id')}, expected {experiment_id}")
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    checkpoint = (run_dir / summary["checkpoint"]).resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Best checkpoint missing: {checkpoint}")
    return checkpoint


def run_group(group_path, smoke_test=None, *, tracker=TRACKER, set_overrides=None, auto_run_ids=False,
              evaluate_test=None, continue_on_error=False):
    from train import main as train_main
    group_path = Path(group_path)
    group = load_config(group_path)
    set_overrides = set_overrides or []
    if evaluate_test is None:
        evaluate_test = bool(group.get("evaluate_test", False))
    keep_checkpoints = bool(group.get("keep_checkpoints", True))
    if not keep_checkpoints and any(entry.get("init_from") is not None for entry in group.get("runs", [])):
        raise ValueError("keep_checkpoints: false cannot be combined with init_from")
    planned = []
    ids = set()
    names = set()
    for entry in group.get("runs", []):
        name = entry.get("name")
        if name is not None:
            if name in names:
                raise ValueError(f"Duplicate entry name in group: {name}")
        if entry.get("init_from") is not None and entry["init_from"] not in names:
            raise ValueError(f"init_from must name an earlier entry: {entry['init_from']}")
        if name is not None:
            names.add(name)
        run_id = entry.get("run_id")
        if not auto_run_ids and run_id in ids:
            raise ValueError(f"Duplicate run ID in group: {run_id}")
        if not auto_run_ids and run_id not in (None, "auto"):
            ids.add(run_id)
        config_path = (group_path.parent / entry["config"]).resolve()
        overrides = {**group.get("overrides", {}), **entry.get("overrides", {}), "seed": entry["seed"]}
        arguments = _override_args(overrides) + set_overrides
        config = apply_overrides(load_config(config_path), arguments)
        planned.append((config, config_path, run_id, arguments, entry))
    if not planned:
        raise ValueError("Group must contain runs with config and seed")
    if auto_run_ids and any(not config.get("logging", {}).get("use_tracker", True)
                            for config, _, _, _, _ in planned):
        raise ValueError(
            "--auto-run-ids requires logging.use_tracker=true; "
            "with the CSV tracker disabled, provide explicit run IDs."
        )
    reserved = []
    for config, path, requested_run_id, overrides, entry in planned:
        csv_tracker = tracker if config.get("logging", {}).get("use_tracker", True) else None
        allocation = "auto" if auto_run_ids else requested_run_id
        if csv_tracker is None and allocation in (None, "auto"):
            run_root = Path(os.getenv("RUNS_DIR", config.get("paths", {}).get("runs_dir", "runs")))
            used = [2]
            if run_root.exists():
                used.extend(int(path.name[4:]) for path in run_root.iterdir()
                            if re.fullmatch(r"run-\d+", path.name))
            candidate = max(used) + 1
            while (run_root / f"run-{candidate:03d}").exists():
                candidate += 1
            allocation = f"run-{candidate:03d}"
        run_id = reserve_run(config, allocation, tracker=csv_tracker)
        reserved.append((config, path, run_id, overrides, allocation, entry))
    collisions = []
    for config, _, run_id, _, allocation, _ in reserved:
        run_root = Path(os.getenv("RUNS_DIR", config.get("paths", {}).get("runs_dir", "runs")))
        existing = run_root / run_id
        if existing.exists() and allocation not in (None, "auto"):
            collisions.append(str(existing))
    if collisions:
        raise ValueError(
            "Artifact run đã tồn tại: "
            + ", ".join(collisions)
            + ". Không rerun ID cũ; giữ artifact/CSV hiện trạng và dùng run-NNN mới."
        )
    completed = {}
    failures = []
    for config, path, run_id, overrides, _, entry in reserved:
        source = entry.get("init_from")
        try:
            if deadline_passed():
                raise RuntimeError("skipped: session deadline too close to start a new run")
            if source is not None:
                if source not in completed:
                    raise RuntimeError(f"skipped: init_from entry {source!r} did not complete")
                run_dir, experiment_id = completed[source]
                checkpoint = stage_checkpoint(run_dir, experiment_id)
                overrides = [*overrides, f"training.initial_checkpoint={checkpoint.as_posix()}"]
            argv = ["--config", str(path), "--run-id", run_id]
            for override in overrides:
                argv.extend(["--set", override])
            if smoke_test is not None:
                argv.append("--smoke-test" if smoke_test else "--no-smoke-test")
            result = train_main(argv)
            run_dir = None if result is None else Path(result)
            if entry.get("name") is not None:
                completed[entry["name"]] = (run_dir, config["experiment_id"])
            if evaluate_test:
                evaluate_completed_run(run_dir, config, tracker)
            if not keep_checkpoints and run_dir is not None:
                # Smoke/bench không chấm test nên không cần checkpoint; full chỉ xóa khi đã có kết quả test.
                profile = load_config(run_dir / "resolved_config.yaml").get("profile")
                if profile == "smoke" or (run_dir / "evaluation/test.json").is_file():
                    (run_dir / "checkpoints/best.safetensors").unlink(missing_ok=True)
        except Exception as error:
            if not continue_on_error:
                raise
            failures.append(f"{run_id} ({config['experiment_id']}): {error}")
            print(f"Run failed, continuing with independent entries: {failures[-1]}")
    if failures:
        raise SystemExit("Failed or skipped runs:\n" + "\n".join(failures))


def evaluate_completed_run(run_dir, config, tracker):
    from evaluate import evaluate_run
    resolved = load_config(Path(run_dir) / "resolved_config.yaml")
    if resolved.get("profile") != "full":
        print(f"Test evaluation skipped for {resolved.get('profile')} run {run_dir}")
        return
    result = evaluate_run(run_dir)
    print(f"Test macro F1 {Path(run_dir).name}: {result['macro_f1']:.6f}")
    if config.get("logging", {}).get("use_tracker", True) and tracker is not None:
        update_tracker(Path(run_dir).name, {f"test_{key}": result[key]
                                            for key in ("macro_f1", "accuracy", "weighted_f1")}, tracker=tracker)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Execute a group with configured or automatically allocated run IDs.")
    parser.add_argument("--group-config", required=True)
    parser.add_argument("--set", dest="overrides", action="append", default=[])
    parser.add_argument(
        "--auto-run-ids",
        action="store_true",
        help="Allocate fresh run IDs from the active tracker/artifact directory instead of group IDs.",
    )
    parser.add_argument("--smoke-test", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--evaluate-test", action=argparse.BooleanOptionalAction, default=None,
                        help="Evaluate test after each completed full run (default: group evaluate_test).")
    parser.add_argument("--continue-on-error", action="store_true",
                        help="Keep running independent entries after a failure; dependents are skipped.")
    args = parser.parse_args(argv)
    run_group(
        args.group_config,
        args.smoke_test,
        set_overrides=args.overrides,
        auto_run_ids=args.auto_run_ids,
        evaluate_test=args.evaluate_test,
        continue_on_error=args.continue_on_error,
    )


if __name__ == "__main__":
    main()
