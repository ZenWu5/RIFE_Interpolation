from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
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

    def run(self, tasks: list[RepairTask]) -> dict[int, TaskExecutionResult]:
        if not tasks:
            return {}
        workers = self._resolve_workers(len(tasks))
        if workers <= 1:
            return self._run_serial(tasks)
        try:
            return self._run_parallel(tasks, workers)
        except Exception:
            return self._run_serial(tasks)

    def _resolve_workers(self, task_count: int) -> int:
        if self.mode == "serial":
            return 1
        if self.mode == "parallel":
            if not self._cuda_enabled():
                return 1
            desired = self.max_workers or 2
            return max(1, min(desired, task_count))
        if not self._cuda_enabled():
            return 1
        desired = self.max_workers or self._auto_parallel_limit()
        return max(1, min(desired, task_count))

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

    def _run_serial(self, tasks: list[RepairTask]) -> dict[int, TaskExecutionResult]:
        backend = self.backend_factory()
        return {task.segment.start_idx: self._execute_task(backend, task) for task in tasks}

    def _run_parallel(self, tasks: list[RepairTask], workers: int) -> dict[int, TaskExecutionResult]:
        local = threading.local()

        def get_backend() -> object:
            backend = getattr(local, "backend", None)
            if backend is None:
                backend = self.backend_factory()
                local.backend = backend
            return backend

        results: dict[int, TaskExecutionResult] = {}
        with ThreadPoolExecutor(max_workers=workers) as executor:
            future_map = {
                executor.submit(self._execute_task, get_backend(), task): task.segment.start_idx
                for task in tasks
            }
            for future in as_completed(future_map):
                results[future_map[future]] = future.result()
        return results

    @staticmethod
    def _execute_task(backend: object, task: RepairTask) -> TaskExecutionResult:
        try:
            frames = backend.infer_segment(task.left_anchor, task.right_anchor, task.segment.length)
            return TaskExecutionResult(task=task, frames=list(frames), repaired=True)
        except Exception as exc:
            return TaskExecutionResult(task=task, frames=None, repaired=False, error=str(exc))
