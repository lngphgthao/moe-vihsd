"""Tải output Kaggle theo version của notebook chung để phân tích offline.

Ba tài khoản cùng là editor của một notebook, nên mọi version (dù tài khoản nào chạy)
đều đọc được bằng credential của một editor bất kỳ. Script chỉ cần một kaggle.json và
danh sách số version; lane (A/B/C) được tự nhận từ tên log runs/lane_<round>_<x><n>.log.

Chỉ tải phần cần cho phân tích:
    experiment_tracker.csv, __huggingface_repos__.json,
    runs/run-*/ (manifest, config, metrics.jsonl, summary, evaluation/, diagnostics/, console.log, ...),
    runs/lane_*.log, runs/analysis/
Không tải: snapshot code (/kaggle/working/code), checkpoint *.safetensors, runs_smoke/,
runs_bench/, và thư mục runs/*/wandb/ (bản offline của W&B; thêm --with-wandb-dir nếu cần).

Cách dùng (từ thư mục code/, sau `pip install kaggle`):
    python scripts/download_kaggle_outputs.py --round d035 --versions 41 42 43
    python scripts/download_kaggle_outputs.py --round d034 --versions 38=A 39=B 40=C
    python scripts/download_kaggle_outputs.py --round d035 --versions 44 --kernel owner/slug

Số version xem trong tab Versions của notebook. Kết quả ghi vào
<dest>/<round>/lane_<X>/ (cùng bố cục kaggle_outputs/ hiện có). File local đã có mà khác
nội dung sẽ được giữ nguyên trừ khi dùng --overwrite. Mỗi lần tải ghi một dòng vào
<dest>/<round>/download_log.jsonl và lane_<X>/kaggle_source.json.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import filecmp
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
SETTINGS_FILE = ROOT / "configs" / "kaggle_notebook.json"
DEFAULT_DEST = ROOT.parent / "kaggle_outputs"
CREDENTIAL_ENV = ("KAGGLE_USERNAME", "KAGGLE_KEY", "KAGGLE_API_TOKEN", "KAGGLE_CONFIG_DIR")
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*")
VERSION = re.compile(r"(\d+)(?:=([A-Za-z]))?")
LANE_LOG = re.compile(r"lane_(?P<group>.+)_(?P<lane>[a-z])\d+\.log")


def analysis_pattern(prefix: str, include_wandb: bool) -> str:
    """Regex cho `kaggle kernels output --file-pattern` (re.search trên đường dẫn tương đối)."""
    p = re.escape(prefix)
    skip_wandb = "" if include_wandb else rf"(?!{p}runs/[^/]+/wandb/)"
    return (rf"^(?!.*\.safetensors$){skip_wandb}"
            rf"{p}(?:experiment_tracker\.csv|__huggingface_repos__\.json|runs/.+)$")


def kaggle_env(config_dir: str | None) -> dict:
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    if config_dir:
        for key in CREDENTIAL_ENV:
            env.pop(key, None)
        env["KAGGLE_CONFIG_DIR"] = str(Path(os.path.expandvars(os.path.expanduser(config_dir))))
    return env


def kaggle(args: list[str], env: dict) -> str:
    result = subprocess.run([sys.executable, "-m", "kaggle", *args], env=env,
                            capture_output=True, text=True, encoding="utf-8", errors="replace")
    if result.returncode != 0:
        raise RuntimeError((result.stderr or result.stdout).strip())
    return result.stdout


def version_status(kernel: str, env: dict) -> str:
    output = kaggle(["kernels", "status", kernel], env)
    match = re.search(r'status "([^"]+)"', output)
    return (match.group(1) if match else output.strip()).split(".")[-1].lower()


def detect_lanes(staging: Path, round_name: str) -> set[str]:
    lanes = set()
    for log in staging.glob("runs/lane_*.log"):
        match = LANE_LOG.fullmatch(log.name)
        if match and (match["group"] == round_name or match["group"].startswith(round_name + "_")):
            lanes.add(match["lane"].upper())
    return lanes


def merge(staging: Path, lane_dir: Path, overwrite: bool) -> dict:
    stats = {"new": 0, "same": 0, "replaced": 0, "conflict": [], "bytes": 0}
    for source in sorted(p for p in staging.rglob("*") if p.is_file()):
        relative = source.relative_to(staging)
        target = lane_dir / relative
        stats["bytes"] += source.stat().st_size
        if target.exists():
            if filecmp.cmp(source, target, shallow=False):
                stats["same"] += 1
                continue
            if not overwrite:
                stats["conflict"].append(relative.as_posix())
                continue
            stats["replaced"] += 1
        else:
            stats["new"] += 1
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(source), str(target))
    return stats


def read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def fmt(value) -> str:
    return f"{value:.4f}" if isinstance(value, (int, float)) else "-"


def report_runs(runs_dir: Path, run_names: set[str]) -> list[str]:
    """In tình trạng các run vừa tải; trả về cảnh báo."""
    warnings = []
    print(f"    {'run':<9} {'exp':<8} {'status':<10} {'val_F1':>7} {'test_F1':>7}  thiếu")
    for name in sorted(run_names):
        run_dir = runs_dir / name
        manifest = read_json(run_dir / "manifest.json") or {}
        summary = read_json(run_dir / "summary.json") or {}
        test = read_json(run_dir / "evaluation" / "test.json") or {}
        missing = [f for f in ("manifest.json", "resolved_config.yaml", "metrics.jsonl", "summary.json",
                               "evaluation/test.json", "evaluation/predictions.json")
                   if not (run_dir / f).is_file()]
        status = manifest.get("status", "?")
        print(f"    {name:<9} {manifest.get('experiment_id', '?'):<8} {status:<10} "
              f"{fmt(summary.get('validation', {}).get('macro_f1')):>7} "
              f"{fmt(test.get('macro_f1')):>7}  {', '.join(missing)}")
        if status != "completed" or missing:
            warnings.append(f"{name}: status={status}" + (f", thiếu {', '.join(missing)}" if missing else ""))
        if "stopped_early" in summary:
            warnings.append(f"{name}: dừng sớm do hết giờ phiên {summary['stopped_early']}")
    return warnings


def main(argv=None) -> int:
    settings = read_json(SETTINGS_FILE) or {}
    parser = argparse.ArgumentParser(description="Tải output Kaggle theo version notebook.")
    parser.add_argument("--round", required=True, help="Tên đợt, ví dụ d035")
    parser.add_argument("--versions", nargs="+", required=True, metavar="N[=LANE]",
                        help="Số version; thêm =A/B/C để chỉ định lane thay vì tự nhận")
    parser.add_argument("--kernel", default=settings.get("kernel"),
                        help=f"owner/slug của notebook (mặc định đọc {SETTINGS_FILE.name})")
    parser.add_argument("--config-dir", default=settings.get("config_dir"),
                        help="Thư mục chứa kaggle.json (mặc định ~/.kaggle)")
    parser.add_argument("--dest", type=Path, default=DEFAULT_DEST, help="Mặc định: ../kaggle_outputs")
    parser.add_argument("--with-wandb-dir", action="store_true", help="Tải cả runs/*/wandb/")
    parser.add_argument("--path-prefix", default="", help="Tiền tố nếu output không nằm ở gốc /kaggle/working")
    parser.add_argument("--overwrite", action="store_true", help="Ghi đè file local khác nội dung")
    args = parser.parse_args(argv)

    if not NAME.fullmatch(args.round):
        parser.error("--round chỉ gồm chữ, số, '_' hoặc '-'")
    if not args.kernel or args.kernel.count("/") != 1:
        parser.error(f"Cần --kernel owner/slug hoặc tạo {SETTINGS_FILE} với khóa \"kernel\"")
    requests = []
    for item in args.versions:
        match = VERSION.fullmatch(item)
        if not match:
            parser.error(f"Version không hợp lệ: {item} (dạng 41 hoặc 41=A)")
        requests.append((match[1], match[2].upper() if match[2] else None))
    if importlib.util.find_spec("kaggle") is None:
        parser.error("Cài Kaggle CLI trước: python -m pip install kaggle")

    env = kaggle_env(args.config_dir)
    round_dir = args.dest / args.round
    round_dir.mkdir(parents=True, exist_ok=True)
    pattern = analysis_pattern(args.path_prefix, args.with_wandb_dir)
    failures = 0

    for version, forced_lane in requests:
        kernel = f"{args.kernel}/{version}"
        print(f"\n=== Version {version} ===")
        try:
            status = version_status(kernel, env)
            print(f"  trạng thái: {status}")
            if status in {"running", "queued", "new_script"}:
                print("  Version chưa chạy xong; bỏ qua.")
                failures += 1
                continue
            if status == "error":
                print("  Version báo lỗi (thường do một lane lỗi); vẫn tải để giữ các run đã xong.")
            # Tải vào thư mục tạm cùng ổ đích, chưa đụng file local cho đến khi biết lane.
            with tempfile.TemporaryDirectory(prefix=".staging_", dir=round_dir) as tmp:
                staging = Path(tmp)
                kaggle(["kernels", "output", kernel, "-p", str(staging), "-o", "-q",
                        "--file-pattern", pattern, "--page-size", "200"], env)
                for log in staging.glob("*.log"):  # log phiên notebook do Kaggle ghi kèm
                    log.replace(staging / "kaggle_session.log")
                if not (staging / "runs").is_dir():
                    print("  Không có runs/ trong output (version smoke/bench, hoặc cần --path-prefix?)")
                    failures += 1
                    continue
                lanes = detect_lanes(staging, args.round)
                lane = forced_lane or (lanes.pop() if len(lanes) == 1 else None)
                if lane is None:
                    found = sorted(p.name for p in staging.glob("runs/lane_*.log"))
                    print(f"  Không xác định được lane cho đợt {args.round}; log có: {found or 'không có'}. "
                          "Version này có đúng đợt không? Nếu đúng, chỉ định bằng "
                          f"{version}=A/B/C.")
                    failures += 1
                    continue
                if forced_lane and lanes and lanes != {forced_lane}:
                    print(f"  ! Chỉ định lane {forced_lane} nhưng log cho thấy {sorted(lanes)}")
                run_names = {p.name for p in (staging / "runs").glob("run-*") if p.is_dir()}
                lane_dir = round_dir / f"lane_{lane}"
                stats = merge(staging, lane_dir, args.overwrite)

            print(f"  -> {lane_dir.name}: {len(run_names)} run, {stats['new']} file mới, "
                  f"{stats['same']} trùng, {stats['replaced']} ghi đè, "
                  f"{len(stats['conflict'])} xung đột, {stats['bytes'] / 1e6:.1f} MB")
            for path in stats["conflict"][:10]:
                print(f"    xung đột (giữ bản local): {path}")
            source = {"kernel": args.kernel, "version": int(version), "kernel_status": status,
                      "downloaded_at": datetime.now(timezone.utc).isoformat(), "runs": sorted(run_names)}
            sources_path = lane_dir / "kaggle_source.json"
            history = read_json(sources_path) or []
            sources_path.write_text(json.dumps(history + [source], indent=2, ensure_ascii=False),
                                    encoding="utf-8")
            with (round_dir / "download_log.jsonl").open("a", encoding="utf-8") as log:
                log.write(json.dumps({**source, "lane": lane, "new": stats["new"], "same": stats["same"],
                                      "replaced": stats["replaced"], "conflicts": len(stats["conflict"]),
                                      "bytes": stats["bytes"]}, ensure_ascii=False) + "\n")
            for warning in report_runs(lane_dir / "runs", run_names):
                print(f"  ! {warning}")
        except Exception as error:  # một version lỗi không chặn các version khác
            failures += 1
            print(f"  Lỗi: {error}", file=sys.stderr)

    lanes = sorted(p for p in round_dir.glob("lane_*") if p.is_dir())
    print(f"\nXong: {round_dir}  ({failures} lỗi)")
    if lanes:
        sources = " ".join(f'--source "{p}"' for p in lanes)
        print("Gộp các lane rồi tổng hợp, ví dụ:\n"
              f'  python scripts/collect_runs.py {sources} --dest "{round_dir / "all_runs"}"\n'
              f'  python scripts/aggregate_results.py --runs-dir "{round_dir / "all_runs"}" '
              f'--output-dir "{round_dir / "analysis"}"')
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
