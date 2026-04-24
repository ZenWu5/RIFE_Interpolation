from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable

import cv2
import numpy as np

from inter_src.utils.progress import NullProgress, ProgressHandle, create_progress
from inter_src.utils.scheduler import SegmentScheduler
from inter_src.utils.types import (
    BlackFrameSegment,
    FrameArray,
    RepairSummary,
    RepairTask,
    TaskExecutionResult,
    VideoData,
)


BackendFactory = Callable[[], object]


@dataclass(slots=True)
class BlackFrameRepairPipeline:
    backend_factory: BackendFactory
    black_threshold: float
    max_interp_frames: int
    gpu_parallel_mode: str = "parallel"
    max_parallel_workers: int | None = None
    device: str | None = None

    def repair(self, video: VideoData) -> RepairSummary:
        detection_progress = create_progress(video.metadata.total_frames, "Detecting black frames")
        try:
            mask = self.detect_black_frame_mask(video.frames, self.black_threshold, detection_progress)
        finally:
            detection_progress.close()
        tasks, total_repairable_frames, segments = self.build_repair_tasks(iter(video.frames), video.metadata, mask)
        task_results = self.run_repair_tasks(tasks)
        output_frames: list[FrameArray] = []
        summary = self.write_repaired_stream(
            frames=iter(video.frames),
            metadata=video.metadata,
            mask=mask,
            task_results=task_results,
            total_repairable_frames=total_repairable_frames,
            total_segments=len(segments),
            repairable_segments_count=len(tasks),
            write_frame=output_frames.append,
        )
        summary.output = VideoData(metadata=video.metadata, frames=output_frames)
        return summary

    @staticmethod
    def detect_black_frame_mask(
        frames: Iterable[FrameArray],
        black_threshold: float,
        progress: ProgressHandle | None = None,
    ) -> list[bool]:
        if black_threshold < 0:
            raise ValueError("black_threshold must be non-negative.")
        handle = progress or NullProgress()
        mask: list[bool] = []
        for frame in frames:
            mask.append(BlackFrameRepairPipeline.is_black_frame(frame, black_threshold))
            handle.update(1)
        return mask

    def build_repair_tasks(
        self,
        frames: Iterable[FrameArray],
        metadata,
        mask: list[bool],
    ) -> tuple[list[RepairTask], int, list[BlackFrameSegment]]:
        segments = self.group_black_frame_mask(mask)
        repairable_segments = self.select_repairable_segments(segments, metadata.total_frames, self.max_interp_frames)
        total_repairable_frames = sum(segment.length for segment in repairable_segments)
        repairable_map = {segment.start_idx: segment for segment in repairable_segments}
        frame_iter = iter(frames)
        previous_valid_frame: FrameArray | None = None
        frame_index = 0
        tasks: list[RepairTask] = []
        while frame_index < metadata.total_frames:
            frame = np.ascontiguousarray(next(frame_iter).copy())
            repairable_segment = repairable_map.get(frame_index)
            if repairable_segment is None:
                if not mask[frame_index]:
                    previous_valid_frame = frame.copy()
                frame_index += 1
                continue

            original_black_frames = [frame]
            for _ in range(repairable_segment.length - 1):
                original_black_frames.append(np.ascontiguousarray(next(frame_iter).copy()))
            right_anchor = np.ascontiguousarray(next(frame_iter).copy())
            tasks.append(
                RepairTask(
                    segment=repairable_segment,
                    left_anchor=np.ascontiguousarray(previous_valid_frame.copy()) if previous_valid_frame is not None else frame,
                    right_anchor=right_anchor,
                    original_black_frames=original_black_frames,
                )
            )
            previous_valid_frame = right_anchor.copy()
            frame_index = repairable_segment.end_idx + 2
        return tasks, total_repairable_frames, segments

    def run_repair_tasks(self, tasks: list[RepairTask]) -> dict[int, TaskExecutionResult]:
        scheduler = SegmentScheduler(
            backend_factory=self.backend_factory,
            mode=self.gpu_parallel_mode,
            max_workers=self.max_parallel_workers,
            device=self.device,
        )
        return scheduler.run(tasks)

    def write_repaired_stream(
        self,
        frames: Iterable[FrameArray],
        metadata,
        mask: list[bool],
        task_results: dict[int, TaskExecutionResult],
        total_repairable_frames: int,
        total_segments: int,
        repairable_segments_count: int,
        write_frame: Callable[[FrameArray], None],
    ) -> RepairSummary:
        repairable_results = {result.task.segment.start_idx: result for result in task_results.values()}
        repaired_segments = 0
        repair_progress = create_progress(total_repairable_frames, "Repairing black frames") if total_repairable_frames else NullProgress()
        frame_iter = iter(frames)
        frame_index = 0
        try:
            while frame_index < metadata.total_frames:
                frame = np.ascontiguousarray(next(frame_iter).copy())
                execution_result = repairable_results.get(frame_index)
                if execution_result is None:
                    write_frame(frame)
                    frame_index += 1
                    continue

                segment_frames, used_repaired_output = self._resolve_segment_frames(execution_result)
                for output_frame in segment_frames:
                    write_frame(output_frame)
                for _ in range(execution_result.task.segment.length - 1):
                    next(frame_iter)
                right_anchor = np.ascontiguousarray(next(frame_iter).copy())
                write_frame(right_anchor)
                if used_repaired_output:
                    repaired_segments += 1
                repair_progress.update(execution_result.task.segment.length)
                frame_index = execution_result.task.segment.end_idx + 2
        finally:
            repair_progress.close()

        skipped_segments = total_segments - repaired_segments
        return RepairSummary(
            output=VideoData(metadata=metadata, frames=[]),
            total_black_frames=sum(1 for value in mask if value),
            total_repairable_frames=total_repairable_frames,
            repaired_segments=repaired_segments,
            skipped_segments=skipped_segments,
            detection_info={
                "segments": total_segments,
                "repairable_segments": repairable_segments_count,
            },
        )

    def repair_stream_to_writer(
        self,
        frames: Iterable[FrameArray],
        metadata,
        mask: list[bool],
        write_frame: Callable[[FrameArray], None],
    ) -> RepairSummary:
        frame_list = [np.ascontiguousarray(frame.copy()) for frame in frames]
        tasks, total_repairable_frames, segments = self.build_repair_tasks(iter(frame_list), metadata, mask)
        task_results = self.run_repair_tasks(tasks)
        return self.write_repaired_stream(
            frames=iter(frame_list),
            metadata=metadata,
            mask=mask,
            task_results=task_results,
            total_repairable_frames=total_repairable_frames,
            total_segments=len(segments),
            repairable_segments_count=len(tasks),
            write_frame=write_frame,
        )

    @staticmethod
    def is_black_frame(frame: FrameArray, black_threshold: float) -> bool:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return float(gray.mean()) <= float(black_threshold)

    @staticmethod
    def group_black_frame_mask(mask: list[bool]) -> list[BlackFrameSegment]:
        segments: list[BlackFrameSegment] = []
        start_idx: int | None = None
        for index, is_black in enumerate(mask):
            if is_black and start_idx is None:
                start_idx = index
            elif not is_black and start_idx is not None:
                segments.append(BlackFrameSegment(start_idx=start_idx, end_idx=index - 1))
                start_idx = None
        if start_idx is not None:
            segments.append(BlackFrameSegment(start_idx=start_idx, end_idx=len(mask) - 1))
        return segments

    @staticmethod
    def select_repairable_segments(
        segments: list[BlackFrameSegment],
        total_frames: int,
        max_interp_frames: int,
    ) -> list[BlackFrameSegment]:
        repairable = []
        for segment in segments:
            if segment.length > max_interp_frames:
                continue
            if segment.start_idx <= 0:
                continue
            if segment.end_idx >= total_frames - 1:
                continue
            repairable.append(segment)
        return repairable

    @staticmethod
    def _build_tasks(frames: list[FrameArray], segments: list[BlackFrameSegment]) -> list[RepairTask]:
        tasks = []
        for segment in segments:
            tasks.append(
                RepairTask(
                    segment=segment,
                    left_anchor=np.ascontiguousarray(frames[segment.start_idx - 1].copy()),
                    right_anchor=np.ascontiguousarray(frames[segment.end_idx + 1].copy()),
                    original_black_frames=[np.ascontiguousarray(frame.copy()) for frame in frames[segment.start_idx : segment.end_idx + 1]],
                )
            )
        return tasks

    @staticmethod
    def _resolve_segment_frames(result: TaskExecutionResult) -> tuple[list[FrameArray], bool]:
        if not result.repaired or result.frames is None:
            return result.task.original_black_frames, False
        frames = list(result.frames)
        expected_count = result.task.segment.length
        if len(frames) != expected_count:
            return result.task.original_black_frames, False
        reference_shape = result.task.original_black_frames[0].shape
        reference_dtype = result.task.original_black_frames[0].dtype
        normalized: list[FrameArray] = []
        for frame in frames:
            if not isinstance(frame, np.ndarray):
                return result.task.original_black_frames, False
            if frame.shape != reference_shape:
                return result.task.original_black_frames, False
            if frame.dtype != reference_dtype:
                frame = frame.astype(reference_dtype, copy=False)
            normalized.append(np.ascontiguousarray(frame))
        return normalized, True
