from __future__ import annotations

from fractions import Fraction
from pathlib import Path
from typing import BinaryIO, Iterator
import re
import subprocess

import av
import numpy as np

from src.utils.progress import NullProgress, ProgressHandle
from src.utils.types import VideoData, VideoMetadata


class FFmpegVideoWriter:
    def __init__(self, output_path: Path, metadata: VideoMetadata, codec: str, pix_fmt: str) -> None:
        self._output_path = output_path
        self._metadata = metadata
        self._codec = codec
        self._pix_fmt = pix_fmt
        self._process: subprocess.Popen[bytes] | None = None
        self._stdin: BinaryIO | None = None

    def __enter__(self) -> "FFmpegVideoWriter":
        self._process = subprocess.Popen(
            self._build_command(),
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        if self._process.stdin is None:
            raise RuntimeError("FFmpegVideoWriter did not expose stdin for rawvideo input.")
        self._stdin = self._process.stdin
        return self

    def write(self, array) -> None:
        if self._process is None or self._stdin is None:
            raise RuntimeError("FFmpegVideoWriter is not open.")
        frame = array if array.flags.c_contiguous else np.ascontiguousarray(array)
        try:
            self._stdin.write(memoryview(frame).cast("B"))
        except BrokenPipeError as exc:
            raise RuntimeError(self._collect_process_error("FFmpeg writer pipe closed unexpectedly.")) from exc

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._process is None:
            return None
        try:
            if self._stdin is not None:
                self._stdin.close()
            return_code = self._process.wait()
            if exc_type is None and return_code != 0:
                raise RuntimeError(self._collect_process_error(f"FFmpeg writer failed with code {return_code}."))
        finally:
            if self._process.stderr is not None:
                self._process.stderr.close()
            self._stdin = None
            self._process = None
        return None

    def _build_command(self) -> list[str]:
        fps = Fraction(str(self._metadata.fps)).limit_denominator(1000)
        return [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-video_size",
            f"{int(self._metadata.width)}x{int(self._metadata.height)}",
            "-framerate",
            f"{fps.numerator}/{fps.denominator}",
            "-i",
            "-",
            "-an",
            "-c:v",
            self._codec,
            "-pix_fmt",
            self._pix_fmt,
            "-crf",
            "0",
            "-preset",
            "ultrafast",
            str(self._output_path),
        ]

    def _collect_process_error(self, prefix: str) -> str:
        if self._process is None or self._process.stderr is None:
            return prefix
        stderr_output = self._process.stderr.read().decode("utf-8", errors="replace").strip()
        if not stderr_output:
            return prefix
        return f"{prefix} {stderr_output}"


class FFmpegVideoIO:
    VIDEO_CODEC = "libx264rgb"
    PIX_FMT = "rgb24"
    DETECTION_FILTER = "format=gray,showinfo"
    NVDEC_DETECTION_FILTER = "hwdownload,format=nv12,format=gray,showinfo"
    NVDEC_RAWVIDEO_FILTER = "hwdownload,format=bgr24"
    REPAIR_THREAD_QUEUE_SIZE = "1024"
    REPAIR_THREADS = "0"
    REPAIR_THREAD_TYPE = "frame"

    def __init__(self, decode_accel: str = "cpu") -> None:
        self.decode_accel = decode_accel

    def probe_video(self, path: str | Path) -> VideoMetadata:
        video_path = Path(path)
        with av.open(str(video_path), mode="r") as container:
            stream = container.streams.video[0]
            fps_value = float(stream.average_rate) if stream.average_rate else 30.0
            width = int(stream.codec_context.width)
            height = int(stream.codec_context.height)
            total_frames = int(stream.frames or 0)
        return VideoMetadata(
            width=width,
            height=height,
            fps=fps_value,
            total_frames=total_frames,
            path=video_path,
        )

    def iter_frames(self, path: str | Path) -> Iterator:
        video_path = Path(path)
        with av.open(str(video_path), mode="r") as container:
            stream = container.streams.video[0]
            for frame in container.decode(stream):
                yield frame.to_ndarray(format="bgr24")

    def iter_rawvideo_frames(self, path: str | Path, metadata: VideoMetadata) -> Iterator:
        command = self.build_repair_rawvideo_command(path, self.decode_accel)
        frame_size = int(metadata.width) * int(metadata.height) * 3
        if frame_size <= 0:
            raise ValueError("Invalid video metadata for rawvideo decoding.")
        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        try:
            if process.stdout is None:
                raise RuntimeError("FFmpeg rawvideo process did not expose stdout for frame reading.")
            while True:
                frame = np.empty((metadata.height, metadata.width, 3), dtype=np.uint8)
                bytes_read = self._read_exact_into(process.stdout, memoryview(frame).cast("B"))
                if bytes_read == 0:
                    break
                if bytes_read != frame_size:
                    raise RuntimeError("FFmpeg rawvideo decode produced a partial frame payload.")
                yield frame
            return_code = process.wait()
            if return_code != 0:
                stderr_output = b""
                if process.stderr is not None:
                    stderr_output = process.stderr.read()
                raise RuntimeError(
                    f"FFmpeg rawvideo decode failed with code {return_code}: {stderr_output.decode('utf-8', errors='replace')}"
                )
        finally:
            if process.stdout is not None:
                process.stdout.close()
            if process.stderr is not None:
                process.stderr.close()
            if process.poll() is None:
                process.kill()
                process.wait()

    def detect_black_mask(
        self,
        path: str | Path,
        metadata: VideoMetadata,
        progress: ProgressHandle | None = None,
    ) -> list[bool]:
        command = self.build_blackframe_command(path, self.decode_accel)
        process = subprocess.Popen(
            command,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        try:
            if process.stderr is None:
                raise RuntimeError("FFmpeg detection process did not expose stderr for parsing.")
            expected_total = metadata.total_frames if metadata.total_frames > 0 else None
            mask = self.parse_detection_stream(process.stderr, expected_total, progress)
            return_code = process.wait()
            if return_code != 0:
                raise RuntimeError(f"FFmpeg detection failed with code {return_code}.")
            return mask
        finally:
            if process.stderr is not None:
                process.stderr.close()
            if process.poll() is None:
                process.kill()
                process.wait()

    @classmethod
    def build_blackframe_command(cls, path: str | Path, decode_accel: str = "cpu") -> list[str]:
        command = [
            "ffmpeg",
            "-hide_banner",
            "-nostats",
            "-loglevel",
            "info",
        ]
        command.extend(cls._decode_accel_args(decode_accel))
        command.extend(
            [
                "-threads",
                "1",
                "-filter_threads",
                "1",
                "-i",
                str(Path(path)),
                "-vf",
                cls._detection_filter_for(decode_accel),
                "-an",
                "-f",
                "null",
                "-",
            ]
        )
        return command

    @classmethod
    def build_repair_rawvideo_command(cls, path: str | Path, decode_accel: str = "cpu") -> list[str]:
        command = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-thread_queue_size",
            cls.REPAIR_THREAD_QUEUE_SIZE,
        ]
        command.extend(cls._decode_accel_args(decode_accel))
        command.extend(
            [
                "-threads",
                cls.REPAIR_THREADS,
                "-thread_type",
                cls.REPAIR_THREAD_TYPE,
                "-i",
                str(Path(path)),
                "-map",
                "0:v:0",
                "-an",
                "-sn",
                "-dn",
            ]
        )
        if decode_accel == "nvdec":
            command.extend(["-vf", cls.NVDEC_RAWVIDEO_FILTER])
        command.extend(
            [
                "-pix_fmt",
                "bgr24",
                "-f",
                "rawvideo",
                "-",
            ]
        )
        return command

    @classmethod
    def build_rawvideo_command(cls, path: str | Path, decode_accel: str = "cpu") -> list[str]:
        return cls.build_repair_rawvideo_command(path, decode_accel)

    @staticmethod
    def parse_detection_stream(
        lines: Iterator[str] | list[str],
        total_frames: int | None,
        progress: ProgressHandle | None = None,
    ) -> list[bool]:
        handle = progress or NullProgress()
        showinfo_pattern = re.compile(
            r"n:\s*(\d+).*?mean:\[(\d+)\].*?stdev:\[([0-9]+(?:\.[0-9]+)?)\]"
        )
        parsed: dict[int, bool] = {}

        for raw_line in lines:
            line = raw_line.strip()
            showinfo_match = showinfo_pattern.search(line)
            if showinfo_match:
                frame_index = int(showinfo_match.group(1))
                mean_value = int(showinfo_match.group(2))
                stdev_value = float(showinfo_match.group(3))
                parsed[frame_index] = mean_value == 0 and stdev_value == 0.0
                handle.update(1)

        expected_total = len(parsed) if total_frames is None else total_frames
        if len(parsed) != expected_total:
            raise ValueError(f"FFmpeg detection output produced {len(parsed)} frames, expected {expected_total}.")
        if set(parsed) != set(range(expected_total)):
            raise ValueError("FFmpeg detection output frame indices are incomplete or out of order.")
        return [parsed[index] for index in range(expected_total)]

    @classmethod
    def parse_detection_output(
        cls,
        lines: list[str],
        total_frames: int | None,
        progress: ProgressHandle | None = None,
    ) -> list[bool]:
        return cls.parse_detection_stream(lines, total_frames, progress)

    @classmethod
    def _detection_filter_for(cls, decode_accel: str) -> str:
        if decode_accel == "nvdec":
            return cls.NVDEC_DETECTION_FILTER
        return cls.DETECTION_FILTER

    @staticmethod
    def _decode_accel_args(decode_accel: str) -> list[str]:
        if decode_accel == "nvdec":
            return [
                "-hwaccel",
                "cuda",
                "-hwaccel_output_format",
                "cuda",
            ]
        return []

    @staticmethod
    def _read_exact_into(stream, buffer_view) -> int:
        total = 0
        target = len(buffer_view)
        while total < target:
            chunk = stream.readinto(buffer_view[total:])
            if not chunk:
                break
            total += chunk
        return total

    def read_video(self, path: str | Path) -> VideoData:
        metadata = self.probe_video(path)
        return VideoData(metadata=metadata, frames=list(self.iter_frames(path)))

    def open_writer(self, path: str | Path, metadata: VideoMetadata) -> FFmpegVideoWriter:
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        return FFmpegVideoWriter(output_path, metadata, self.VIDEO_CODEC, self.PIX_FMT)

    def write_video(self, path: str | Path, video: VideoData) -> None:
        with self.open_writer(path, video.metadata) as writer:
            for array in video.frames:
                writer.write(array)
