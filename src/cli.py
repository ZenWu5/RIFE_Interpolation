from __future__ import annotations

import argparse
from dataclasses import replace

from src.backend.rife_backend import RIFEBackend, RIFEBackendConfig
from src.interpolator import BlackFrameRepairPipeline
from src.io.ffmpeg_io import FFmpegVideoIO
from src.utils.progress import create_progress


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Repair short black-frame video segments with a standalone RIFE backend.",
    )
    parser.add_argument("--input", "-i", required=True, help="Path to the source video.")
    parser.add_argument("--output", "-o", required=True, help="Path to the repaired output video.")
    parser.add_argument("--max-interp-frames", type=int, default=10, help="Maximum number of consecutive black frames allowed for interpolation.")
    parser.add_argument("--device", "-d", default=None, help="Torch device for RIFE inference, e.g. cpu, cuda, cuda:0.")
    parser.add_argument("--precision","-p", choices=("fp32", "fp16", "bf16"), default="fp32", help="Inference precision preference.")
    parser.add_argument(
        "--decode-accel",
        choices=("cpu", "nvdec"),
        default="cpu",
        help="FFmpeg decode path for black-frame detection and streaming repair input.",
    )
    parser.add_argument(
        "--gpu-parallel-mode",
        choices=("auto", "serial", "parallel"),
        default="parallel",
        help="GPU segment scheduling mode.",
    )
    parser.add_argument("--workers", "-w", type=int, default=None, help="Maximum parallel segment workers.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    backend_config = RIFEBackendConfig(
        device=args.device,
        precision=args.precision,
    )
    pipeline = BlackFrameRepairPipeline(
        backend_factory=lambda: RIFEBackend(backend_config),
        max_interp_frames=args.max_interp_frames,
        gpu_parallel_mode=args.gpu_parallel_mode,
        workers=args.workers,
        device=args.device,
    )
    io_backend = FFmpegVideoIO(decode_accel=args.decode_accel)
    metadata = io_backend.probe_video(args.input)
    detection_progress = create_progress(metadata.total_frames, "Detecting black frames")
    try:
        mask = io_backend.detect_black_mask(args.input, metadata, detection_progress)
    finally:
        detection_progress.close()
    if metadata.total_frames != len(mask):
        metadata = replace(metadata, total_frames=len(mask))
    with io_backend.open_writer(args.output, metadata) as writer:
        pipeline.repair_streaming(
            frames=io_backend.iter_rawvideo_frames(args.input, metadata),
            metadata=metadata,
            mask=mask,
            write_frame=writer.write,
        )
    return 0
