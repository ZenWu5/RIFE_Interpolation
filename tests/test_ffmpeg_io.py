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
    def test_parse_detection_stream_updates_progress_incrementally(self) -> None:
        lines = iter(
            [
                "[Parsed_showinfo_1 @ 000001] n:   0 pts:      0 pts_time:0 fmt:gray mean:[0] stdev:[0.0]",
                "[Parsed_showinfo_1 @ 000001] n:   1 pts:      1 pts_time:1 fmt:gray mean:[255] stdev:[0.0]",
                "[Parsed_showinfo_1 @ 000001] n:   2 pts:      2 pts_time:2 fmt:gray mean:[0] stdev:[0.0]",
            ]
        )

        class CountingProgress:
            def __init__(self) -> None:
                self.total = 0

            def update(self, amount: int = 1) -> None:
                self.total += amount

        progress = CountingProgress()

        mask = FFmpegVideoIO.parse_detection_stream(lines, total_frames=3, progress=progress)

        self.assertEqual(mask, [True, False, True])
        self.assertEqual(progress.total, 3)

    def test_parse_detection_output_restores_complete_mask(self) -> None:
        lines = [
            "[Parsed_showinfo_1 @ 000001] n:   0 pts:      0 pts_time:0 fmt:gray mean:[0] stdev:[0.0]",
            "[Parsed_showinfo_1 @ 000001] n:   1 pts:      1 pts_time:1 fmt:gray mean:[255] stdev:[0.0]",
            "[Parsed_showinfo_1 @ 000001] n:   2 pts:      2 pts_time:2 fmt:gray mean:[0] stdev:[0.0]",
        ]

        mask = FFmpegVideoIO.parse_detection_stream(lines, total_frames=3)

        self.assertEqual(mask, [True, False, True])

    def test_parse_detection_output_rejects_missing_frames(self) -> None:
        lines = [
            "[Parsed_showinfo_1 @ 000001] n:   0 pts:      0 pts_time:0 fmt:gray mean:[0] stdev:[0.0]",
            "[Parsed_showinfo_1 @ 000001] n:   2 pts:      2 pts_time:2 fmt:gray mean:[0] stdev:[0.0]",
        ]

        with self.assertRaises(ValueError):
            FFmpegVideoIO.parse_detection_stream(lines, total_frames=3)

    def test_parse_detection_output_only_accepts_full_black_frames(self) -> None:
        lines = [
            "[Parsed_showinfo_1 @ 000001] n:   0 pts:      0 pts_time:0 fmt:gray mean:[0] stdev:[0.0]",
            "[Parsed_showinfo_1 @ 000001] n:   1 pts:      1 pts_time:1 fmt:gray mean:[1] stdev:[0.0]",
            "[Parsed_showinfo_1 @ 000001] n:   2 pts:      2 pts_time:2 fmt:gray mean:[0] stdev:[1.0]",
        ]

        mask = FFmpegVideoIO.parse_detection_stream(lines, total_frames=3)

        self.assertEqual(mask, [True, False, False])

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

    def test_rawvideo_iteration_matches_decoded_frames(self) -> None:
        frames = [make_pattern_frame(4), make_pattern_frame(5)]
        video = VideoData(
            metadata=VideoMetadata(width=16, height=16, fps=24.0, total_frames=len(frames)),
            frames=frames,
        )
        io_backend = FFmpegVideoIO()

        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir) / "rawvideo.mp4"
            io_backend.write_video(output_path, video)
            metadata = io_backend.probe_video(output_path)
            restored = list(io_backend.iter_rawvideo_frames(output_path, metadata))

        self.assertEqual(len(restored), len(frames))
        for original, decoded in zip(frames, restored):
            self.assertTrue(np.array_equal(original, decoded))


if __name__ == "__main__":
    unittest.main()
