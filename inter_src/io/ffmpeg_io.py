from __future__ import annotations

from fractions import Fraction
from pathlib import Path
from typing import Iterator
import re
import subprocess

import av
import numpy as np

from inter_src.utils.progress import NullProgress, ProgressHandle
from inter_src.utils.types import VideoData, VideoMetadata


class FFmpegVideoWriter:
    def __init__(self, output_path: Path, metadata: VideoMetadata, codec: str, pix_fmt: str) -> None:
        self._output_path = output_path
        self._metadata = metadata
        self._codec = codec
        self._pix_fmt = pix_fmt
        self._container: av.container.OutputContainer | None = None
        self._stream: av.video.stream.VideoStream | None = None

    def __enter__(self) -> "FFmpegVideoWriter":
        self._container = av.open(str(self._output_path), mode="w")
        rate = Fraction(max(1, round(self._metadata.fps)), 1)
        self._stream = self._container.add_stream(self._codec, rate=rate)
        self._stream.width = int(self._metadata.width)
        self._stream.height = int(self._metadata.height)
        self._stream.pix_fmt = self._pix_fmt
        self._stream.options = {"crf": "0", "preset": "ultrafast"}
        return self

    def write(self, array) -> None:
        if self._container is None or self._stream is None:
            raise RuntimeError("FFmpegVideoWriter is not open.")
        frame = av.VideoFrame.from_ndarray(array[:, :, ::-1], format="rgb24")
        for packet in self._stream.encode(frame):
            self._container.mux(packet)

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._container is None or self._stream is None:
            return None
        for packet in self._stream.encode(None):
            self._container.mux(packet)
        self._container.close()
        self._container = None
        self._stream = None
        return None


class FFmpegVideoIO:
    VIDEO_CODEC = "libx264rgb"
    PIX_FMT = "rgb24"
    DETECTION_FILTER = "format=gray,showinfo"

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
        command = self.build_rawvideo_command(path)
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
                payload = self._read_exact(process.stdout, frame_size)
                if not payload:
                    break
                if len(payload) != frame_size:
                    raise RuntimeError("FFmpeg rawvideo decode produced a partial frame payload.")
                frame = np.frombuffer(payload, dtype=np.uint8).reshape((metadata.height, metadata.width, 3))
                yield np.ascontiguousarray(frame)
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
        command = self.build_blackframe_command(path)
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
    def build_blackframe_command(cls, path: str | Path) -> list[str]:
        return [
            "ffmpeg",
            "-hide_banner",
            "-nostats",
            "-loglevel",
            "info",
            "-threads",
            "1",
            "-filter_threads",
            "1",
            "-i",
            str(Path(path)),
            "-vf",
            cls.DETECTION_FILTER,
            "-an",
            "-f",
            "null",
            "-",
        ]

    @staticmethod
    def build_rawvideo_command(path: str | Path) -> list[str]:
        return [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(Path(path)),
            "-map",
            "0:v:0",
            "-an",
            "-sn",
            "-dn",
            "-pix_fmt",
            "bgr24",
            "-f",
            "rawvideo",
            "-",
        ]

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

    @staticmethod
    def _read_exact(stream, expected_size: int) -> bytes:
        chunks = bytearray()
        while len(chunks) < expected_size:
            chunk = stream.read(expected_size - len(chunks))
            if not chunk:
                break
            chunks.extend(chunk)
        return bytes(chunks)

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
