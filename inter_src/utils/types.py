from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


FrameArray = np.ndarray


@dataclass(slots=True, frozen=True)
class VideoMetadata:
    width: int
    height: int
    fps: float
    total_frames: int
    path: Path | None = None


@dataclass(slots=True)
class VideoData:
    metadata: VideoMetadata
    frames: list[FrameArray]


@dataclass(slots=True, frozen=True)
class BlackFrameSegment:
    start_idx: int
    end_idx: int

    @property
    def length(self) -> int:
        return self.end_idx - self.start_idx + 1


@dataclass(slots=True, frozen=True)
class RepairTask:
    segment: BlackFrameSegment
    left_anchor: FrameArray
    right_anchor: FrameArray
    original_black_frames: list[FrameArray]


@dataclass(slots=True)
class TaskExecutionResult:
    task: RepairTask
    frames: list[FrameArray] | None = None
    repaired: bool = False
    error: str | None = None


@dataclass(slots=True)
class RepairSummary:
    output: VideoData
    total_black_frames: int
    total_repairable_frames: int
    repaired_segments: int
    skipped_segments: int
    detection_info: dict[str, Any] = field(default_factory=dict)

