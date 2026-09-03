from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from .config import PipelineConfig
from .pipeline import GolfActionPipeline, write_result


PROJECT_ROOT = Path(__file__).resolve().parents[2]
VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".avi", ".m4v"}


def _add_common_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--runtime-dir",
        type=Path,
        default=PROJECT_ROOT / "runtime",
        help="Thư mục chung chứa cache/ và outputs/ (mặc định: runtime)",
    )
    parser.add_argument(
        "--detector-model", type=Path, default=PROJECT_ROOT / "models/pose/yolo/best.pt"
    )
    parser.add_argument(
        "--pose-model", type=Path, default=PROJECT_ROOT / "models/pose/simcc/best.pt"
    )
    parser.add_argument(
        "--classifier-model", type=Path, default=PROJECT_ROOT / "models/clf/best.pt"
    )
    parser.add_argument(
        "--gate-model", type=Path, default=PROJECT_ROOT / "models/stroke_gate/best.pt"
    )
    parser.add_argument(
        "--tracker", type=Path, default=PROJECT_ROOT / "configs/bytetrack_10fps.yaml"
    )
    parser.add_argument(
        "--strategy", choices=("score_fusion", "direct_gate"), default="score_fusion"
    )
    parser.add_argument(
        "--device",
        default="cuda:0",
        help="Thiết bị inference; mặc định cuda:0. Dùng cpu chỉ để debug.",
    )
    parser.add_argument("--no-cache", action="store_true", help="Không đọc/ghi pose cache")
    parser.add_argument(
        "--save-clips",
        action="store_true",
        help="Render MP4 cho từng candidate; yêu cầu ffmpeg có trên PATH",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python main.py",
        description="Golf scene extraction và phân loại swing/putt bằng Baseline 3.2c.",
    )
    subparsers = parser.add_subparsers(dest="mode", required=True)

    single = subparsers.add_parser("single", help="Xử lý một video")
    _add_common_arguments(single)
    single.add_argument("--input", required=True, type=Path, help="Đường dẫn video đầu vào")
    single.add_argument(
        "--output",
        type=Path,
        help="File JSON đầu ra; mặc định runtime/outputs/<video>.json",
    )

    batch = subparsers.add_parser("batch", help="Xử lý toàn bộ video trong một thư mục")
    _add_common_arguments(batch)
    batch.add_argument(
        "--input-dir", required=True, type=Path, help="Thư mục chứa video đầu vào"
    )
    batch.add_argument(
        "--output-dir",
        type=Path,
        help="Thư mục JSON đầu ra; mặc định runtime/outputs",
    )
    batch.add_argument(
        "--recursive", action="store_true", help="Tìm video trong cả thư mục con"
    )
    batch.add_argument(
        "--pattern",
        default="*",
        help="Glob lọc theo đường dẫn tương đối, ví dụ chunk_0*.mp4",
    )
    batch.add_argument(
        "--fail-fast", action="store_true", help="Dừng batch ngay khi một video lỗi"
    )
    return parser


def _validate_video(path: Path) -> Path:
    resolved = path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Không tìm thấy video đầu vào: {resolved}")
    if resolved.suffix.lower() not in VIDEO_EXTENSIONS:
        raise ValueError(f"Định dạng video không được hỗ trợ: {resolved.suffix}")
    return resolved


def _discover_batch(input_dir: Path, recursive: bool, pattern: str = "*") -> list[Path]:
    resolved = input_dir.resolve()
    if not resolved.is_dir():
        raise NotADirectoryError(f"Không tìm thấy thư mục đầu vào: {resolved}")
    candidates = resolved.rglob("*") if recursive else resolved.iterdir()
    return sorted(
        path.resolve()
        for path in candidates
        if path.is_file()
        and path.suffix.lower() in VIDEO_EXTENSIONS
        and path.relative_to(resolved).match(pattern)
    )


def _build_pipeline(args: argparse.Namespace) -> GolfActionPipeline:
    runtime_dir = args.runtime_dir.resolve()
    cache_dir = runtime_dir / "cache"
    config = PipelineConfig(
        device=args.device,
        cache_enabled=not args.no_cache,
    ).with_strategy(args.strategy)
    return GolfActionPipeline(
        detector_model_path=args.detector_model,
        pose_model_path=args.pose_model,
        classifier_model_path=args.classifier_model,
        gate_model_path=args.gate_model,
        tracker_path=args.tracker,
        cache_dir=cache_dir,
        config=config,
    )


def _render_clips(video: Path, result: dict[str, Any], destination: Path) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("--save-clips yêu cầu ffmpeg có trên PATH")
    destination.mkdir(parents=True, exist_ok=True)
    for candidate in result["candidates"]:
        output = destination / f"{candidate['id']}_{candidate['label']}.mp4"
        subprocess.run(
            [
                ffmpeg,
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-ss",
                f"{candidate['start_seconds']:.6f}",
                "-i",
                str(video),
                "-t",
                f"{candidate['duration_seconds']:.6f}",
                "-map",
                "0:v:0",
                "-map",
                "0:a?",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "18",
                "-c:a",
                "aac",
                "-movflags",
                "+faststart",
                str(output),
            ],
            check=True,
        )


def _output_stems(videos: list[Path]) -> dict[Path, str]:
    counts = {stem: sum(item.stem == stem for item in videos) for stem in {v.stem for v in videos}}
    output: dict[Path, str] = {}
    for video in videos:
        if counts[video.stem] == 1:
            output[video] = video.stem
        else:
            token = hashlib.sha1(str(video).encode("utf-8")).hexdigest()[:8]
            output[video] = f"{video.stem}_{token}"
    return output


def _run_single(args: argparse.Namespace) -> int:
    video = _validate_video(args.input)
    output_path = (
        args.output.resolve()
        if args.output is not None
        else args.runtime_dir.resolve() / "outputs" / f"{video.stem}.json"
    )
    pipeline = _build_pipeline(args)
    result = pipeline.process(video)
    write_result(result, output_path)
    if args.save_clips:
        _render_clips(video, result, output_path.parent / f"{output_path.stem}_clips")
    diagnostics = result["diagnostics"]
    print(
        f"Hoàn tất: {diagnostics['candidate_count']} candidate(s), "
        f"overlap suppressed={diagnostics['overlap_suppressed_count']}, "
        f"{diagnostics['timing_seconds']['total']:.2f}s, "
        f"RTF={diagnostics['real_time_factor']:.3f}"
    )
    print(f"Output: {output_path}")
    return 0


def _run_batch(args: argparse.Namespace) -> int:
    videos = _discover_batch(args.input_dir, args.recursive, args.pattern)
    if not videos:
        raise RuntimeError(f"Không tìm thấy video được hỗ trợ trong {args.input_dir.resolve()}")
    output_dir = (
        args.output_dir.resolve()
        if args.output_dir is not None
        else args.runtime_dir.resolve() / "outputs"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    pipeline = _build_pipeline(args)
    stems = _output_stems(videos)
    items: list[dict[str, Any]] = []

    for index, video in enumerate(videos, start=1):
        output_path = output_dir / f"{stems[video]}.json"
        print(f"[{index}/{len(videos)}] {video}", flush=True)
        try:
            result = pipeline.process(video)
            write_result(result, output_path)
            if args.save_clips:
                _render_clips(video, result, output_dir / f"{stems[video]}_clips")
            diagnostics = result["diagnostics"]
            items.append(
                {
                    "input": str(video),
                    "output": str(output_path),
                    "status": "success",
                    "candidate_count": diagnostics["candidate_count"],
                    "overlap_suppressed_count": diagnostics[
                        "overlap_suppressed_count"
                    ],
                    "processing_seconds": diagnostics["timing_seconds"]["total"],
                    "real_time_factor": diagnostics["real_time_factor"],
                }
            )
            print(
                f"  -> {diagnostics['candidate_count']} candidate(s), "
                f"overlap suppressed={diagnostics['overlap_suppressed_count']}, "
                f"{diagnostics['timing_seconds']['total']:.2f}s, "
                f"RTF={diagnostics['real_time_factor']:.3f}",
                flush=True,
            )
        except Exception as error:
            items.append(
                {
                    "input": str(video),
                    "output": str(output_path),
                    "status": "failed",
                    "error": f"{type(error).__name__}: {error}",
                }
            )
            print(f"  FAILED: {items[-1]['error']}", file=sys.stderr, flush=True)
            if args.fail_fast:
                break

    succeeded = sum(item["status"] == "success" for item in items)
    failed = sum(item["status"] == "failed" for item in items)
    summary = {
        "schema_version": "1.0",
        "mode": "batch",
        "input_directory": str(args.input_dir.resolve()),
        "output_directory": str(output_dir),
        "discovered": len(videos),
        "processed": len(items),
        "succeeded": succeeded,
        "failed": failed,
        "items": items,
    }
    summary_path = output_dir / "batch_summary.json"
    write_result(summary, summary_path)
    print(f"Batch summary: {summary_path}")
    return 1 if failed else 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return _run_single(args) if args.mode == "single" else _run_batch(args)
    except Exception as error:
        print(f"Lỗi: {type(error).__name__}: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
