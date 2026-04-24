from __future__ import annotations

from dataclasses import dataclass


class ProgressHandle:
    def update(self, amount: int = 1) -> None:
        del amount

    def close(self) -> None:
        return None


class NullProgress(ProgressHandle):
    pass


@dataclass(slots=True)
class _TqdmProgress(ProgressHandle):
    bar: object

    def update(self, amount: int = 1) -> None:
        self.bar.update(amount)

    def close(self) -> None:
        self.bar.close()


def create_progress(total: int, description: str) -> ProgressHandle:
    try:
        from tqdm import tqdm  # type: ignore
    except ImportError:
        return NullProgress()
    return _TqdmProgress(tqdm(total=total, desc=description))

