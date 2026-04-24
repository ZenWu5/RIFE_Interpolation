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
class _OutputChunk:
    start_idx: int
    frames: list[FrameArray]
    repair_progress_units: int = 0
    repaired_segment: bool = False


@dataclass(slots=True)
class BlackFrameRepairPipeline:
    backend_factory: BackendFactory
    max_interp_frames: int
    gpu_parallel_mode: str = "parallel"
    workers: int | None = None
    device: str | None = None

    @staticmethod
    def detect_black_frame_mask(
        frames: Iterable[FrameArray],
        progress: ProgressHandle | None = None,
    ) -> list[bool]:
        handle = progress or NullProgress()
        mask: list[bool] = []
        for frame in frames:
            mask.append(BlackFrameRepairPipeline.is_black_frame(frame))
            handle.update(1)
        return mask

    def repair_streaming(
        self,
        frames: Iterable[FrameArray],
        metadata,
        mask: list[bool],
        write_frame: Callable[[FrameArray], None],
    ) -> RepairSummary:
        segments = self.group_black_frame_mask(mask)
        repairable_segments = self.select_repairable_segments(segments, metadata.total_frames, self.max_interp_frames)
        total_repairable_frames = sum(segment.length for segment in repairable_segments)
        repairable_map = {segment.start_idx: segment for segment in repairable_segments}
        all_segments_map = {segment.start_idx: segment for segment in segments}
        pending_chunks: dict[int, _OutputChunk] = {}
        pending_tasks: dict[int, RepairTask] = {}
        scheduler = SegmentScheduler(
            backend_factory=self.backend_factory,
            mode=self.gpu_parallel_mode,
            max_workers=self.workers,
            device=self.device,
        )
        repaired_segments = 0
        repair_progress = create_progress(total_repairable_frames, "Repairing black frames") if total_repairable_frames else NullProgress()
        frame_iter = iter(frames)
        frame_index = 0
        next_output_index = 0
        previous_valid_frame: FrameArray | None = None
        try:
            while frame_index < metadata.total_frames:
                frame = np.ascontiguousarray(next(frame_iter).copy())
                if not mask[frame_index]:
                    pending_chunks[frame_index] = _OutputChunk(start_idx=frame_index, frames=[frame])
                    previous_valid_frame = frame.copy()
                    frame_index += 1
                    repaired_segments, next_output_index = self._flush_ready_chunks(
                        scheduler=scheduler,
                        pending_tasks=pending_tasks,
                        pending_chunks=pending_chunks,
                        next_output_index=next_output_index,
                        write_frame=write_frame,
                        repair_progress=repair_progress,
                        repaired_segments=repaired_segments,
                        blocking=False,
                    )
                    continue

                segment = all_segments_map.get(frame_index)
                if segment is None:
                    raise RuntimeError(f"Missing black frame segment metadata for frame {frame_index}.")
                original_black_frames = [frame]
                for _ in range(segment.length - 1):
                    original_black_frames.append(np.ascontiguousarray(next(frame_iter).copy()))
                right_anchor: FrameArray | None = None
                if segment.end_idx < metadata.total_frames - 1:
                    right_anchor = np.ascontiguousarray(next(frame_iter).copy())
                repairable_segment = repairable_map.get(segment.start_idx)
                if repairable_segment is not None and previous_valid_frame is not None and right_anchor is not None:
                    task = RepairTask(
                        segment=repairable_segment,
                        left_anchor=np.ascontiguousarray(previous_valid_frame.copy()),
                        right_anchor=np.ascontiguousarray(right_anchor.copy()),
                        original_black_frames=original_black_frames,
                    )
                    pending_tasks[segment.start_idx] = task
                    scheduler.submit(task)
                else:
                    frames_to_write = list(original_black_frames)
                    if right_anchor is not None:
                        frames_to_write.append(right_anchor)
                    pending_chunks[segment.start_idx] = _OutputChunk(
                        start_idx=segment.start_idx,
                        frames=frames_to_write,
                    )
                if right_anchor is not None:
                    previous_valid_frame = right_anchor.copy()
                    frame_index = segment.end_idx + 2
                else:
                    frame_index = segment.end_idx + 1
                repaired_segments, next_output_index = self._flush_ready_chunks(
                    scheduler=scheduler,
                    pending_tasks=pending_tasks,
                    pending_chunks=pending_chunks,
                    next_output_index=next_output_index,
                    write_frame=write_frame,
                    repair_progress=repair_progress,
                    repaired_segments=repaired_segments,
                    blocking=False,
                )
            repaired_segments, next_output_index = self._flush_ready_chunks(
                scheduler=scheduler,
                pending_tasks=pending_tasks,
                pending_chunks=pending_chunks,
                next_output_index=next_output_index,
                write_frame=write_frame,
                repair_progress=repair_progress,
                repaired_segments=repaired_segments,
                blocking=True,
            )
            if next_output_index != metadata.total_frames:
                raise RuntimeError(
                    f"Streaming repair wrote {next_output_index} frames, expected {metadata.total_frames}."
                )
        finally:
            scheduler.close()
            repair_progress.close()

        skipped_segments = len(segments) - repaired_segments
        return RepairSummary(
            output=VideoData(metadata=metadata, frames=[]),
            total_black_frames=sum(1 for value in mask if value),
            total_repairable_frames=total_repairable_frames,
            repaired_segments=repaired_segments,
            skipped_segments=skipped_segments,
            detection_info={
                "segments": len(segments),
                "repairable_segments": len(repairable_segments),
            },
        )

    def _flush_ready_chunks(
        self,
        scheduler: SegmentScheduler,
        pending_tasks: dict[int, RepairTask],
        pending_chunks: dict[int, _OutputChunk],
        next_output_index: int,
        write_frame: Callable[[FrameArray], None],
        repair_progress: ProgressHandle,
        repaired_segments: int,
        blocking: bool,
    ) -> tuple[int, int]:
        pending_chunks.update(self._materialize_completed_results(scheduler.collect_completed(), pending_tasks))
        while True:
            chunk = pending_chunks.get(next_output_index)
            if chunk is not None:
                for output_frame in chunk.frames:
                    write_frame(output_frame)
                if chunk.repair_progress_units:
                    repair_progress.update(chunk.repair_progress_units)
                if chunk.repaired_segment:
                    repaired_segments += 1
                next_output_index += len(chunk.frames)
                del pending_chunks[chunk.start_idx]
                continue
            if next_output_index in pending_tasks and blocking:
                result = scheduler.wait_for(next_output_index)
                pending_chunks.update(self._materialize_completed_results({next_output_index: result}, pending_tasks))
                continue
            break
        return repaired_segments, next_output_index

    def _materialize_completed_results(
        self,
        results: dict[int, TaskExecutionResult],
        pending_tasks: dict[int, RepairTask],
    ) -> dict[int, _OutputChunk]:
        chunks: dict[int, _OutputChunk] = {}
        for start_idx, result in results.items():
            task = pending_tasks.pop(start_idx)
            segment_frames, used_repaired_output = self._resolve_segment_frames(result)
            chunk_frames = list(segment_frames)
            chunk_frames.append(task.right_anchor)
            chunks[start_idx] = _OutputChunk(
                start_idx=start_idx,
                frames=chunk_frames,
                repair_progress_units=task.segment.length,
                repaired_segment=used_repaired_output,
            )
        return chunks

    @staticmethod
    def is_black_frame(frame: FrameArray) -> bool:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return bool(np.all(gray == 0))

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
