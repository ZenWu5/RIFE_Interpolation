import tempfile
import unittest
from pathlib import Path

import numpy as np

from inter_src.io.ffmpeg_io import FFmpegVideoIO
from inter_src.utils.types import VideoData, VideoMetadata


def make_pattern_frame(seed: int) -> np.ndarray:
    frame = np.zeros((16, 16, 3), dtype=np.uint8)
    frame[:, :, 0] = (seed * 37) % 256
    frame[:, :, 1] = np.arange(16, dtype=np.uint8).reshape(1, 16)
    frame[:, :, 2] = np.arange(16, dtype=np.uint8).reshape(16, 1)
    return frame


class FFmpegIOTests(unittest.TestCase):
    def test_roundtrip_preserves_pixels_exactly(self) -> None:
        frames = [make_pattern_frame(1), make_pattern_frame(2), make_pattern_frame(3)]
        video = VideoData(
            metadata=VideoMetadata(width=16, height=16, fps=24.0, total_frames=len(frames)),
            frames=frames,
        )
        io_backend = FFmpegVideoIO()

        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir) / "roundtrip.mp4"
            io_backend.write_video(output_path, video)
            restored = io_backend.read_video(output_path)

        self.assertEqual(len(restored.frames), len(frames))
        for original, decoded in zip(frames, restored.frames):
            self.assertTrue(np.array_equal(original, decoded))


if __name__ == "__main__":
    unittest.main()
