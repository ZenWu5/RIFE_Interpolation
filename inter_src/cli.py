from __future__ import annotations

import argparse

from inter_src.backend.rife_backend import RIFEBackend, RIFEBackendConfig
from inter_src.interpolator import BlackFrameRepairPipeline
from inter_src.io.ffmpeg_io import FFmpegVideoIO
from inter_src.utils.progress import create_progress


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Repair short black-frame video segments with a standalone RIFE backend.",
    )
    parser.add_argument("--input", "-i", required=True, help="Path to the source video.")
    parser.add_argument("--output", "-o", required=True, help="Path to the repaired output video.")
    parser.add_argument("--black-threshold", type=float, default=10.0, help="Mean grayscale threshold for black-frame detection.")
    parser.add_argument("--max-interp-frames", type=int, default=10, help="Maximum number of consecutive black frames allowed for interpolation.")
    parser.add_argument("--device", "-d", default=None, help="Torch device for RIFE inference, e.g. cpu, cuda, cuda:0.")
    parser.add_argument("--precision", choices=("fp32", "fp16", "bf16"), default="fp32", help="Inference precision preference.")
    parser.add_argument(
        "--gpu-parallel-mode",
        choices=("auto", "serial", "parallel"),
        default="parallel",
        help="GPU segment scheduling mode.",
    )
    parser.add_argument("--max-parallel-workers", "-w", type=int, default=None, help="Maximum parallel segment workers.")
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
        black_threshold=args.black_threshold,
        max_interp_frames=args.max_interp_frames,
        gpu_parallel_mode=args.gpu_parallel_mode,
        max_parallel_workers=args.max_parallel_workers,
        device=args.device,
    )
    io_backend = FFmpegVideoIO()
    metadata = io_backend.probe_video(args.input)
    detection_progress = create_progress(metadata.total_frames, "Detecting black frames")
    try:
        mask = pipeline.detect_black_frame_mask(io_backend.iter_frames(args.input), args.black_threshold, detection_progress)
    finally:
        detection_progress.close()
    with io_backend.open_writer(args.output, metadata) as writer:
        pipeline.repair_stream_to_writer(
            frames=io_backend.iter_frames(args.input),
            metadata=metadata,
            mask=mask,
            write_frame=writer.write,
        )
    return 0
