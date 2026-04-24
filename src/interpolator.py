from __future__ import annotations

from dataclasses import dataclass
import queue
import threading
from typing import Callable, Iterable

import cv2
import numpy as np

from src.utils.progress import NullProgress, ProgressHandle, create_progress
from src.utils.scheduler import SegmentScheduler
from src.utils.types import (
    BlackFrameSegment,
    FrameArray,
    RepairSummary,
    RepairTask,
    TaskExecutionResult,
    VideoData,
)


BackendFactory = Callable[[], object]
_END_OF_STREAM = object()
_FRAME_PREFETCH_CAPACITY = 256
_WRITE_QUEUE_CAPACITY = 64


@dataclass(slots=True)
class _OutputChunk:
    start_idx: int
    frames: list[FrameArray]
    repair_progress_units: int = 0
    repaired_segment: bool = False


@dataclass(slots=True)
class _PipelineStats:
    tasks_submitted: int = 0
    max_frame_queue_depth: int = 0
    max_write_queue_depth: int = 0


@dataclass(slots=True)
class _DecodeProducer:
    queue: "queue.Queue[object]"
    thread: threading.Thread
    errors: list[BaseException]


@dataclass(slots=True)
class _WriterConsumer:
    queue: "queue.Queue[object]"
    thread: threading.Thread
    errors: list[BaseException]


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
        stats = _PipelineStats()
        scheduler = SegmentScheduler(
            backend_factory=self.backend_factory,
            mode=self.gpu_parallel_mode,
            max_workers=self.workers,
            device=self.device,
        )
        repaired_segments = 0
        repair_progress = create_progress(total_repairable_frames, "Repairing black frames") if total_repairable_frames else NullProgress()
        decode_producer = self._start_decode_producer(frames, stats)
        writer_consumer = self._start_writer_consumer(write_frame, stats)
        frame_index = 0
        next_output_index = 0
        previous_valid_frame: FrameArray | None = None
        try:
            while frame_index < metadata.total_frames:
                frame = self._read_prefetched_frame(decode_producer)
                if not mask[frame_index]:
                    pending_chunks[frame_index] = _OutputChunk(start_idx=frame_index, frames=[frame])
                    previous_valid_frame = frame
                    frame_index += 1
                    repaired_segments, next_output_index = self._flush_ready_chunks(
                        scheduler=scheduler,
                        pending_tasks=pending_tasks,
                        pending_chunks=pending_chunks,
                        next_output_index=next_output_index,
                        emit_chunk=lambda chunk: self._emit_chunk(writer_consumer, chunk, repair_progress, stats),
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
                    original_black_frames.append(self._read_prefetched_frame(decode_producer))
                right_anchor: FrameArray | None = None
                if segment.end_idx < metadata.total_frames - 1:
                    right_anchor = self._read_prefetched_frame(decode_producer)
                repairable_segment = repairable_map.get(segment.start_idx)
                if repairable_segment is not None and previous_valid_frame is not None and right_anchor is not None:
                    task = RepairTask(
                        segment=repairable_segment,
                        left_anchor=self._copy_frame(previous_valid_frame),
                        right_anchor=self._copy_frame(right_anchor),
                        original_black_frames=[self._copy_frame(candidate) for candidate in original_black_frames],
                    )
                    pending_tasks[segment.start_idx] = task
                    scheduler.submit(task)
                    stats.tasks_submitted += 1
                else:
                    frames_to_write = list(original_black_frames)
                    if right_anchor is not None:
                        frames_to_write.append(right_anchor)
                    pending_chunks[segment.start_idx] = _OutputChunk(
                        start_idx=segment.start_idx,
                        frames=frames_to_write,
                    )
                if right_anchor is not None:
                    previous_valid_frame = right_anchor
                    frame_index = segment.end_idx + 2
                else:
                    frame_index = segment.end_idx + 1
                repaired_segments, next_output_index = self._flush_ready_chunks(
                    scheduler=scheduler,
                    pending_tasks=pending_tasks,
                    pending_chunks=pending_chunks,
                    next_output_index=next_output_index,
                    emit_chunk=lambda chunk: self._emit_chunk(writer_consumer, chunk, repair_progress, stats),
                    repair_progress=repair_progress,
                    repaired_segments=repaired_segments,
                    blocking=False,
                )
            repaired_segments, next_output_index = self._flush_ready_chunks(
                scheduler=scheduler,
                pending_tasks=pending_tasks,
                pending_chunks=pending_chunks,
                next_output_index=next_output_index,
                emit_chunk=lambda chunk: self._emit_chunk(writer_consumer, chunk, repair_progress, stats),
                repair_progress=repair_progress,
                repaired_segments=repaired_segments,
                blocking=True,
            )
            if next_output_index != metadata.total_frames:
                raise RuntimeError(
                    f"Streaming repair wrote {next_output_index} frames, expected {metadata.total_frames}."
                )
        finally:
            self._stop_decode_producer(decode_producer)
            self._stop_writer_consumer(writer_consumer)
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
                "tasks_submitted": stats.tasks_submitted,
                "max_frame_queue_depth": stats.max_frame_queue_depth,
                "max_write_queue_depth": stats.max_write_queue_depth,
            },
        )

    def _flush_ready_chunks(
        self,
        scheduler: SegmentScheduler,
        pending_tasks: dict[int, RepairTask],
        pending_chunks: dict[int, _OutputChunk],
        next_output_index: int,
        emit_chunk: Callable[[_OutputChunk], None],
        repair_progress: ProgressHandle,
        repaired_segments: int,
        blocking: bool,
    ) -> tuple[int, int]:
        pending_chunks.update(self._materialize_completed_results(scheduler.collect_completed(), pending_tasks))
        while True:
            chunk = pending_chunks.get(next_output_index)
            if chunk is not None:
                emit_chunk(chunk)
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
    def _start_decode_producer(frames: Iterable[FrameArray], stats: _PipelineStats) -> _DecodeProducer:
        frame_queue: "queue.Queue[object]" = queue.Queue(maxsize=_FRAME_PREFETCH_CAPACITY)
        errors: list[BaseException] = []

        def producer() -> None:
            try:
                for frame in frames:
                    frame_queue.put(frame)
                    stats.max_frame_queue_depth = max(stats.max_frame_queue_depth, frame_queue.qsize())
            except BaseException as exc:  # pragma: no cover - exercised in integration
                errors.append(exc)
            finally:
                frame_queue.put(_END_OF_STREAM)

        thread = threading.Thread(target=producer, name="repair-decode-producer", daemon=True)
        thread.start()
        return _DecodeProducer(queue=frame_queue, thread=thread, errors=errors)

    @staticmethod
    def _read_prefetched_frame(producer: _DecodeProducer) -> FrameArray:
        item = producer.queue.get()
        try:
            if item is _END_OF_STREAM:
                if producer.errors:
                    raise RuntimeError("Decode producer failed.") from producer.errors[0]
                raise RuntimeError("Decode producer ended before all expected frames were consumed.")
            if not isinstance(item, np.ndarray):
                raise RuntimeError("Decode producer emitted an invalid frame payload.")
            return item
        finally:
            producer.queue.task_done()

    @staticmethod
    def _stop_decode_producer(producer: _DecodeProducer) -> None:
        producer.thread.join()

    @staticmethod
    def _start_writer_consumer(
        write_frame: Callable[[FrameArray], None],
        stats: _PipelineStats,
    ) -> _WriterConsumer:
        write_queue: "queue.Queue[object]" = queue.Queue(maxsize=_WRITE_QUEUE_CAPACITY)
        errors: list[BaseException] = []

        def consumer() -> None:
            while True:
                item = write_queue.get()
                try:
                    if item is _END_OF_STREAM:
                        return
                    if not isinstance(item, _OutputChunk):
                        raise RuntimeError("Writer consumer received an invalid output chunk.")
                    for frame in item.frames:
                        write_frame(frame)
                except BaseException as exc:  # pragma: no cover - exercised in integration
                    errors.append(exc)
                    return
                finally:
                    write_queue.task_done()

        thread = threading.Thread(target=consumer, name="repair-writer-consumer", daemon=True)
        thread.start()
        return _WriterConsumer(queue=write_queue, thread=thread, errors=errors)

    @staticmethod
    def _emit_chunk(
        consumer: _WriterConsumer,
        chunk: _OutputChunk,
        repair_progress: ProgressHandle,
        stats: _PipelineStats,
    ) -> None:
        consumer.queue.put(chunk)
        stats.max_write_queue_depth = max(stats.max_write_queue_depth, consumer.queue.qsize())
        if chunk.repair_progress_units:
            repair_progress.update(chunk.repair_progress_units)

    @staticmethod
    def _stop_writer_consumer(consumer: _WriterConsumer) -> None:
        consumer.queue.put(_END_OF_STREAM)
        consumer.thread.join()
        if consumer.errors:
            raise RuntimeError("Writer consumer failed.") from consumer.errors[0]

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
            normalized_frame = BlackFrameRepairPipeline._normalize_output_frame(frame, reference_dtype)
            if normalized_frame is None:
                return result.task.original_black_frames, False
            normalized.append(normalized_frame)
        return normalized, True

    @staticmethod
    def _copy_frame(frame: FrameArray) -> FrameArray:
        return frame.copy(order="C")

    @staticmethod
    def _normalize_output_frame(frame: FrameArray, reference_dtype) -> FrameArray | None:
        normalized = frame
        if normalized.dtype != reference_dtype:
            normalized = normalized.astype(reference_dtype, copy=False)
        if not normalized.flags.c_contiguous:
            normalized = np.ascontiguousarray(normalized)
        if normalized.dtype != reference_dtype:
            return None
        return normalized
