"""Tests for Feng input, 2TCM simulation, frames, and noise."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.integrate import cumulative_trapezoid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.compartment import ki_true, tissue_tac
from src.frames import frame_average, frame_schedule
from src.input_function import feng_input
from src.noise import add_noise, noise_sd


def _fine_grid(tmax: float = 60.0, dt: float = 0.01) -> np.ndarray:
    return np.arange(0.0, tmax + dt / 2.0, dt)


def test_feng_peak_in_first_minute() -> None:
    t = _fine_grid()
    cp = feng_input(t)
    t_peak = float(t[np.argmax(cp)])
    assert 0.0 < t_peak < 1.0
    assert float(cp.max()) > float(cp[-1])


def test_ki_true_mean_parameters() -> None:
    # Relative-Patlak means: K1=0.81, k2=0.38, k3=0.1 => Ki ≈ 0.169 /min
    assert abs(ki_true(0.81, 0.38, 0.10) - 0.16875) < 1e-12


def test_k3_zero_approaches_equilibrium() -> None:
    t = _fine_grid()
    cp = feng_input(t)
    ct = tissue_tac(t, cp, K1=0.81, k2=0.38, k3=0.0, k4=0.0)
    late = ct[-500:]
    assert float(np.std(late) / (np.mean(late) + 1e-12)) < 0.05


def test_k2_k3_zero_is_k1_times_integral_cp() -> None:
    t = _fine_grid()
    cp = feng_input(t)
    ct = tissue_tac(t, cp, K1=0.5, k2=0.0, k3=0.0, k4=0.0)
    expected = 0.5 * cumulative_trapezoid(cp, t, initial=0.0)
    rel = float(np.linalg.norm(ct - expected) / np.linalg.norm(expected))
    assert rel < 0.02


def test_irreversible_tac_keeps_rising_late() -> None:
    t = _fine_grid()
    cp = feng_input(t)
    ct = tissue_tac(t, cp, K1=0.81, k2=0.38, k3=0.10, k4=0.0)
    assert ct[int(50 / 0.01)] < ct[-1]


def test_frame_schedule_has_26_frames_and_60_min() -> None:
    starts, ends = frame_schedule()
    assert len(starts) == 26
    assert abs(float(ends[-1]) - 60.0) < 1e-9
    assert np.all(ends > starts)


def test_frame_average_shape() -> None:
    t = _fine_grid()
    cp = feng_input(t)
    ct = tissue_tac(t, cp, 0.81, 0.38, 0.10)
    starts, ends = frame_schedule()
    frames = frame_average(t, ct, starts, ends)
    assert frames.shape == (26,)
    assert np.all(np.isfinite(frames))


def test_noise_increases_with_sc() -> None:
    t = _fine_grid()
    cp = feng_input(t)
    ct = tissue_tac(t, cp, 0.81, 0.38, 0.10)
    starts, ends = frame_schedule()
    frames = frame_average(t, ct, starts, ends)
    sd_low = noise_sd(frames, starts, ends, sc=0.1)
    sd_high = noise_sd(frames, starts, ends, sc=1.0)
    assert np.all(sd_high > sd_low)

    noisy = add_noise(frames, starts, ends, sc=1.0, rng=np.random.default_rng(0))
    assert noisy.shape == frames.shape
    assert not np.allclose(noisy, frames)
