from __future__ import annotations

from pathlib import Path

import cv2

from inter_src.utils.types import VideoData, VideoMetadata


class OpenCVVideoIO:
    def read_video(self, path: str | Path) -> VideoData:
        video_path = Path(path)
        capture = cv2.VideoCapture(str(video_path))
        if not capture.isOpened():
            raise FileNotFoundError(f"Unable to open input video: {video_path}")
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 30.0)
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        frames = []
        try:
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                frames.append(frame)
        finally:
            capture.release()
        metadata = VideoMetadata(
            width=width,
            height=height,
            fps=fps,
            total_frames=len(frames),
            path=video_path,
        )
        return VideoData(metadata=metadata, frames=frames)

    def write_video(self, path: str | Path, video: VideoData, codec: str = "mp4v") -> None:
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*((codec.upper() + "    ")[:4]))
        writer = cv2.VideoWriter(
            str(output_path),
            fourcc,
            max(1.0, video.metadata.fps),
            (int(video.metadata.width), int(video.metadata.height)),
        )
        if not writer.isOpened():
            raise RuntimeError(f"Unable to create output video: {output_path} (codec={codec})")
        try:
            for frame in video.frames:
                writer.write(frame)
        finally:
            writer.release()

