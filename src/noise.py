"""Noise models for simulated frame-averaged TACs."""

from __future__ import annotations

import numpy as np

# F-18 physical decay constant [1/min]
LAMBDA_F18 = np.log(2.0) / 109.8


def noise_sd(
    c_frames: np.ndarray,
    starts: np.ndarray,
    ends: np.ndarray,
    sc: float = 1.0,
) -> np.ndarray:
    """Wu & Carson (2002) noise standard deviation on frame values.

    SD_m = Sc * sqrt( c_m * exp(lambda * t_m) / dt_m )
    """
    tm = 0.5 * (starts + ends)
    dtm = ends - starts
    return sc * np.sqrt(np.clip(c_frames, 0.0, None) * np.exp(LAMBDA_F18 * tm) / dtm)


def add_noise(
    c_frames: np.ndarray,
    starts: np.ndarray,
    ends: np.ndarray,
    sc: float = 1.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Add Gaussian noise to frame-averaged concentrations."""
    if rng is None:
        rng = np.random.default_rng()
    sd = noise_sd(c_frames, starts, ends, sc=sc)
    return c_frames + rng.normal(0.0, 1.0, size=c_frames.shape) * sd
