"""Dataset generation utilities for supervised Ki learning."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import numpy as np

from .compartment import ki_true
from .frames import frame_average, frame_schedule
from .input_function import feng_input
from .noise import add_noise

# Mean K1, k2, k3 from the Relative-Patlak literature, 40 % standard deviation
PARAM_MEAN = np.array([0.81, 0.38, 0.10])
PARAM_REL_SD = 0.4
SC_LEVELS = (0.1, 0.3, 1.0)


def sample_params(
    rng: np.random.Generator,
    n: int,
    mean: np.ndarray = PARAM_MEAN,
    rel_sd: float = PARAM_REL_SD,
) -> np.ndarray:
    """Draw exactly n rows of (K1, k2, k3); rows with a value <= 0 are redrawn."""
    mean = np.asarray(mean, dtype=float)
    params = rng.normal(mean, rel_sd * mean, size=(n, 3))
    bad = (params <= 0).any(axis=1)
    while bad.any():
        params[bad] = rng.normal(mean, rel_sd * mean, size=(int(bad.sum()), 3))
        bad = (params <= 0).any(axis=1)
    return params


def simulate_frames(
    params: np.ndarray,
    t: np.ndarray,
    cp: np.ndarray,
    starts: np.ndarray,
    ends: np.ndarray,
) -> np.ndarray:
    """Noise-free frame averages for many curves at once, shape (n, n_frames).

    Same result as ``tissue_tac`` + ``frame_average`` per curve (k4 = 0, vb = 0),
    but the convolution with exp(-(k2 + k3) t) is computed recursively,
    E_i = E_(i-1) * exp(-(k2 + k3) dt) + Cp_i, for all curves in parallel.
    """
    K1, k2, k3 = np.asarray(params, dtype=float).T
    dt = float(t[1] - t[0])
    beta = k2 + k3
    decay = np.exp(-beta * dt)

    # Trapped part: k3 * running sum of Cp, identical for all curves
    cp_sum = frame_average(t, np.cumsum(cp), starts, ends)

    # Exchanging part: accumulate the recursive convolution frame by frame
    exp_mean = np.zeros((len(beta), len(starts)))
    state = np.zeros_like(beta)
    frame_masks = [(t >= a) & (t < b) for a, b in zip(starts, ends)]
    frame_of = np.full(len(t), -1)
    for m, mask in enumerate(frame_masks):
        frame_of[mask] = m
    for i, m in enumerate(frame_of):
        state = state * decay + cp[i]
        if m >= 0:
            exp_mean[:, m] += state
    exp_mean /= [mask.sum() for mask in frame_masks]

    scale = (K1 / beta * dt)[:, None]
    return scale * (k3[:, None] * cp_sum + k2[:, None] * exp_mean)


def make_dataset(
    n: int,
    seed: int = 0,
    sc_levels: tuple[float, ...] = SC_LEVELS,
    dt: float = 0.01,
    param_mean: np.ndarray = PARAM_MEAN,
    input_params: Mapping[str, float] | None = None,
) -> dict[str, np.ndarray]:
    """Simulate n noisy TACs with known Ki and an 80/10/10 split.

    Returns X (n, 26) noisy frames, y true Ki, sc noise level per curve,
    params (K1, k2, k3) and the index arrays train, val and test.
    ``param_mean`` and ``input_params`` allow deliberately shifted test data.
    """
    rng = np.random.default_rng(seed)
    starts, ends = frame_schedule()
    t = np.arange(0.0, ends[-1] + dt / 2.0, dt)
    cp = feng_input(t, input_params)

    params = sample_params(rng, n, mean=param_mean)
    clean = simulate_frames(params, t, cp, starts, ends)
    sc = rng.choice(np.asarray(sc_levels, dtype=float), size=n)
    X = add_noise(clean, starts, ends, sc=sc[:, None], rng=rng)

    train, val, test = split_indices(n, rng)
    return dict(
        X=X.astype(np.float32),
        y=ki_true(*params.T).astype(np.float32),
        sc=sc,
        params=params,
        train=train,
        val=val,
        test=test,
    )


def split_indices(
    n: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Random, disjoint 80/10/10 split of range(n)."""
    order = rng.permutation(n)
    n_train, n_val = int(0.8 * n), int(0.1 * n)
    return tuple(np.split(order, [n_train, n_train + n_val]))


@dataclass
class Standardizer:
    """Mean/SD scaling. Fit on training data only to avoid leakage."""

    mean: np.ndarray
    sd: np.ndarray

    @classmethod
    def fit(cls, a: np.ndarray) -> "Standardizer":
        return cls(mean=a.mean(axis=0), sd=a.std(axis=0))

    def transform(self, a: np.ndarray) -> np.ndarray:
        return (a - self.mean) / self.sd

    def inverse(self, a: np.ndarray) -> np.ndarray:
        return a * self.sd + self.mean


def save_dataset(path: str | Path, data: dict[str, np.ndarray]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **data)


def load_dataset(path: str | Path) -> dict[str, np.ndarray]:
    with np.load(path) as f:
        return {k: f[k] for k in f.files}
