import time
import unittest
from dataclasses import dataclass

import numpy as np

from inter_src.interpolator import BlackFrameRepairPipeline
from inter_src.utils.types import VideoData, VideoMetadata


def make_frame(value: int) -> np.ndarray:
    return np.full((4, 4, 3), value, dtype=np.uint8)


@dataclass
class FakeBackend:
    wrong_count: bool = False
    delay_map: dict[int, float] | None = None

    def infer_segment(self, left_frame: np.ndarray, right_frame: np.ndarray, num_frames: int) -> list[np.ndarray]:
        del right_frame
        if self.delay_map:
            time.sleep(self.delay_map.get(int(left_frame[0, 0, 0]), 0.0))
        count = num_frames - 1 if self.wrong_count and num_frames > 0 else num_frames
        return [make_frame(100 + index) for index in range(count)]


class InterpolatorTests(unittest.TestCase):
    def test_repair_streaming_replaces_only_repairable_black_segments_and_keeps_frame_count(self) -> None:
        frames = [
            make_frame(10),
            make_frame(0),
            make_frame(0),
            make_frame(40),
            make_frame(50),
            make_frame(0),
        ]
        video = VideoData(
            metadata=VideoMetadata(width=4, height=4, fps=24.0, total_frames=len(frames)),
            frames=frames,
        )
        pipeline = BlackFrameRepairPipeline(
            backend_factory=lambda: FakeBackend(),
            max_interp_frames=3,
            gpu_parallel_mode="serial",
        )
        mask = pipeline.detect_black_frame_mask(iter(video.frames))
        output_frames: list[np.ndarray] = []

        result = pipeline.repair_streaming(
            frames=iter(video.frames),
            metadata=video.metadata,
            mask=mask,
            write_frame=output_frames.append,
        )

        self.assertEqual(len(output_frames), len(frames))
        self.assertTrue(np.array_equal(output_frames[0], frames[0]))
        self.assertTrue(np.array_equal(output_frames[3], frames[3]))
        self.assertTrue(np.array_equal(output_frames[4], frames[4]))
        self.assertTrue(np.array_equal(output_frames[5], frames[5]))
        self.assertTrue(np.array_equal(output_frames[1], make_frame(100)))
        self.assertTrue(np.array_equal(output_frames[2], make_frame(101)))
        self.assertEqual(result.total_black_frames, 3)
        self.assertEqual(result.total_repairable_frames, 2)
        self.assertEqual(result.repaired_segments, 1)
        self.assertEqual(result.skipped_segments, 1)

    def test_failed_inference_falls_back_to_original_black_frames(self) -> None:
        frames = [make_frame(10), make_frame(0), make_frame(0), make_frame(40)]
        video = VideoData(
            metadata=VideoMetadata(width=4, height=4, fps=24.0, total_frames=len(frames)),
            frames=frames,
        )
        pipeline = BlackFrameRepairPipeline(
            backend_factory=lambda: FakeBackend(wrong_count=True),
            max_interp_frames=3,
            gpu_parallel_mode="serial",
        )
        mask = pipeline.detect_black_frame_mask(iter(video.frames))
        output_frames: list[np.ndarray] = []

        result = pipeline.repair_streaming(
            frames=iter(video.frames),
            metadata=video.metadata,
            mask=mask,
            write_frame=output_frames.append,
        )

        self.assertTrue(np.array_equal(output_frames[1], frames[1]))
        self.assertTrue(np.array_equal(output_frames[2], frames[2]))
        self.assertEqual(result.repaired_segments, 0)
        self.assertEqual(result.skipped_segments, 1)
        self.assertEqual(result.total_repairable_frames, 2)

    def test_parallel_streaming_keeps_output_order_when_segments_finish_out_of_order(self) -> None:
        frames = [
            make_frame(10),
            make_frame(0),
            make_frame(20),
            make_frame(30),
            make_frame(0),
            make_frame(40),
        ]
        video = VideoData(
            metadata=VideoMetadata(width=4, height=4, fps=24.0, total_frames=len(frames)),
            frames=frames,
        )
        pipeline = BlackFrameRepairPipeline(
            backend_factory=lambda: FakeBackend(delay_map={10: 0.05, 30: 0.0}),
            max_interp_frames=2,
            gpu_parallel_mode="parallel",
            workers=2,
            device="cuda:0",
        )
        mask = pipeline.detect_black_frame_mask(iter(video.frames))
        output_frames: list[np.ndarray] = []

        pipeline.repair_streaming(
            frames=iter(video.frames),
            metadata=video.metadata,
            mask=mask,
            write_frame=output_frames.append,
        )

        self.assertTrue(np.array_equal(output_frames[1], make_frame(100)))
        self.assertTrue(np.array_equal(output_frames[4], make_frame(100)))
        self.assertTrue(np.array_equal(output_frames[0], frames[0]))
        self.assertTrue(np.array_equal(output_frames[2], frames[2]))
        self.assertTrue(np.array_equal(output_frames[3], frames[3]))
        self.assertTrue(np.array_equal(output_frames[5], frames[5]))

    def test_streaming_supports_true_single_pass_repair(self) -> None:
        frames = [
            make_frame(10),
            make_frame(0),
            make_frame(0),
            make_frame(40),
            make_frame(50),
        ]
        metadata = VideoMetadata(width=4, height=4, fps=24.0, total_frames=len(frames))
        pipeline = BlackFrameRepairPipeline(
            backend_factory=lambda: FakeBackend(),
            max_interp_frames=3,
            gpu_parallel_mode="serial",
        )
        mask = [False, True, True, False, False]
        written_frames: list[np.ndarray] = []

        result = pipeline.repair_streaming(
            frames=iter(frames),
            metadata=metadata,
            mask=mask,
            write_frame=written_frames.append,
        )

        self.assertEqual(len(written_frames), len(frames))
        self.assertTrue(np.array_equal(written_frames[0], frames[0]))
        self.assertTrue(np.array_equal(written_frames[3], frames[3]))
        self.assertTrue(np.array_equal(written_frames[4], frames[4]))
        self.assertTrue(np.array_equal(written_frames[1], make_frame(100)))
        self.assertTrue(np.array_equal(written_frames[2], make_frame(101)))
        self.assertEqual(result.repaired_segments, 1)


if __name__ == "__main__":
    unittest.main()
