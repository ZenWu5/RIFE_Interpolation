from __future__ import annotations

from fractions import Fraction
from pathlib import Path
from typing import Iterator

import av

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
