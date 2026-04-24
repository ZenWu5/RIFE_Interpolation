from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Callable
import threading

import torch

from inter_src.utils.types import RepairTask, TaskExecutionResult


BackendFactory = Callable[[], object]


@dataclass(slots=True)
class SegmentScheduler:
    backend_factory: BackendFactory
    mode: str = "auto"
    max_workers: int | None = None
    device: str | None = None
    _resolved_workers: int | None = field(default=None, init=False, repr=False)
    _executor: ThreadPoolExecutor | None = field(default=None, init=False, repr=False)
    _thread_local: threading.local = field(default_factory=threading.local, init=False, repr=False)
    _serial_backend: object | None = field(default=None, init=False, repr=False)
    _futures: dict[int, tuple[Future[TaskExecutionResult], RepairTask]] = field(default_factory=dict, init=False, repr=False)
    _completed: dict[int, TaskExecutionResult] = field(default_factory=dict, init=False, repr=False)
    _parallel_disabled: bool = field(default=False, init=False, repr=False)

    def run(self, tasks: list[RepairTask]) -> dict[int, TaskExecutionResult]:
        if not tasks:
            return {}
        try:
            self._ensure_started(len(tasks))
        except Exception:
            return self._run_serial(tasks)
        for task in tasks:
            self.submit(task)
        results = self.close()
        self._completed.clear()
        return results

    def submit(self, task: RepairTask) -> None:
        if task.segment.start_idx in self._completed or task.segment.start_idx in self._futures:
            raise ValueError(f"Task for segment {task.segment.start_idx} already submitted.")
        try:
            workers = self._ensure_started()
        except Exception:
            self._parallel_disabled = True
            workers = 1
        if workers <= 1 or self._parallel_disabled:
            backend = self._get_serial_backend()
            self._completed[task.segment.start_idx] = self._execute_task(backend, task)
            return
        if self._executor is None:
            self._parallel_disabled = True
            backend = self._get_serial_backend()
            self._completed[task.segment.start_idx] = self._execute_task(backend, task)
            return
        try:
            future = self._executor.submit(self._execute_with_thread_backend, task)
        except Exception:
            self._parallel_disabled = True
            backend = self._get_serial_backend()
            self._completed[task.segment.start_idx] = self._execute_task(backend, task)
            return
        self._futures[task.segment.start_idx] = (future, task)

    def collect_completed(self) -> dict[int, TaskExecutionResult]:
        completed = dict(self._completed)
        self._completed.clear()
        done_keys = [key for key, (future, _) in self._futures.items() if future.done()]
        for key in done_keys:
            future, task = self._futures.pop(key)
            completed[key] = self._resolve_future_result(future, task)
        return completed

    def wait_for(self, start_idx: int) -> TaskExecutionResult:
        if start_idx in self._completed:
            return self._completed.pop(start_idx)
        future_entry = self._futures.pop(start_idx, None)
        if future_entry is None:
            raise KeyError(f"No task found for segment {start_idx}.")
        future, task = future_entry
        return self._resolve_future_result(future, task)

    def close(self) -> dict[int, TaskExecutionResult]:
        results = self.collect_completed()
        for key in list(self._futures):
            results[key] = self.wait_for(key)
        if self._executor is not None:
            self._executor.shutdown(wait=True, cancel_futures=False)
            self._executor = None
        self._resolved_workers = None
        self._serial_backend = None
        self._parallel_disabled = False
        return results

    def _resolve_workers(self, task_count: int | None = None) -> int:
        if self.mode == "serial":
            return 1
        if self.mode == "parallel":
            if not self._cuda_enabled():
                return 1
            desired = self.max_workers or 2
            return max(1, min(desired, task_count)) if task_count is not None else desired
        if not self._cuda_enabled():
            return 1
        desired = self.max_workers or self._auto_parallel_limit()
        return max(1, min(desired, task_count)) if task_count is not None else desired

    def _cuda_enabled(self) -> bool:
        if self.device:
            return self.device.startswith("cuda")
        return torch.cuda.is_available()

    def _auto_parallel_limit(self) -> int:
        if not torch.cuda.is_available():
            return 1
        try:
            props = torch.cuda.get_device_properties(torch.cuda.current_device())
        except Exception:
            return 1
        return 2 if getattr(props, "total_memory", 0) >= 8 * 1024**3 else 1

    def _ensure_started(self, task_count: int | None = None) -> int:
        if self._resolved_workers is None:
            self._resolved_workers = self._resolve_workers(task_count)
            if self._resolved_workers > 1 and not self._parallel_disabled:
                self._executor = ThreadPoolExecutor(max_workers=self._resolved_workers)
        return self._resolved_workers

    def _get_serial_backend(self) -> object:
        if self._serial_backend is None:
            self._serial_backend = self.backend_factory()
        return self._serial_backend

    def _execute_with_thread_backend(self, task: RepairTask) -> TaskExecutionResult:
        backend = getattr(self._thread_local, "backend", None)
        if backend is None:
            backend = self.backend_factory()
            self._thread_local.backend = backend
        return self._execute_task(backend, task)

    def _resolve_future_result(self, future: Future[TaskExecutionResult], task: RepairTask) -> TaskExecutionResult:
        try:
            return future.result()
        except Exception:
            self._parallel_disabled = True
            backend = self._get_serial_backend()
            return self._execute_task(backend, task)

    def _run_serial(self, tasks: list[RepairTask]) -> dict[int, TaskExecutionResult]:
        backend = self._get_serial_backend()
        return {task.segment.start_idx: self._execute_task(backend, task) for task in tasks}

    @staticmethod
    def _execute_task(backend: object, task: RepairTask) -> TaskExecutionResult:
        try:
            frames = backend.infer_segment(task.left_anchor, task.right_anchor, task.segment.length)
            return TaskExecutionResult(task=task, frames=list(frames), repaired=True)
        except Exception as exc:
            return TaskExecutionResult(task=task, frames=None, repaired=False, error=str(exc))
