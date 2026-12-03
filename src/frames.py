"""Frame timing and frame averaging for dynamic PET simulation."""

from __future__ import annotations

import numpy as np

# 60 min, 26 frames as in EJNMMI Physics 2024:
# 8 x 15 s, 8 x 60 s, 10 x 300 s
DEFAULT_DURATIONS_MIN = [0.25] * 8 + [1.0] * 8 + [5.0] * 10


def frame_schedule(
    durations: list[float] | np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return frame start and end times in minutes."""
    durs = np.asarray(
        DEFAULT_DURATIONS_MIN if durations is None else durations,
        dtype=float,
    )
    ends = np.cumsum(durs)
    starts = ends - durs
    return starts, ends


def frame_midpoints(starts: np.ndarray, ends: np.ndarray) -> np.ndarray:
    """Mid-frame times in minutes."""
    return 0.5 * (starts + ends)


def frame_average(
    t: np.ndarray,
    c: np.ndarray,
    starts: np.ndarray,
    ends: np.ndarray,
) -> np.ndarray:
    """Average a fine-grid curve into PET frames [start, end)."""
    values = []
    for a, b in zip(starts, ends):
        mask = (t >= a) & (t < b)
        if not np.any(mask):
            raise ValueError(f"No samples in frame [{a}, {b})")
        values.append(float(c[mask].mean()))
    return np.asarray(values, dtype=float)
