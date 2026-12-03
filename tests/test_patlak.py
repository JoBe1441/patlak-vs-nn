"""Tests for Patlak graphical analysis."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.compartment import ki_true, tissue_tac
from src.frames import frame_average, frame_midpoints, frame_schedule
from src.input_function import feng_input
from src.noise import add_noise
from src.patlak import patlak, patlak_xy


def _simulate_mean_case(dt: float = 0.01):
    t = np.arange(0.0, 60.0 + dt / 2.0, dt)
    cp = feng_input(t)
    K1, k2, k3 = 0.81, 0.38, 0.10
    ct = tissue_tac(t, cp, K1, k2, k3, k4=0.0)
    starts, ends = frame_schedule()
    t_mid = frame_midpoints(starts, ends)
    ct_frames = frame_average(t, ct, starts, ends)
    return t, cp, t_mid, ct_frames, ki_true(K1, k2, k3), starts, ends


def test_patlak_noise_free_within_two_percent() -> None:
    t, cp, t_mid, ct_frames, ki, _, _ = _simulate_mean_case()
    ki_hat, v0 = patlak(t_mid, ct_frames, t, cp, t_star=20.0)
    rel_err = abs(ki_hat - ki) / ki
    assert rel_err < 0.02
    assert np.isfinite(v0)


def test_patlak_plot_is_linear_after_tstar() -> None:
    t, cp, t_mid, ct_frames, _, _, _ = _simulate_mean_case()
    x, y = patlak_xy(t_mid, ct_frames, t, cp)
    mask = t_mid >= 20.0
    # R^2 of linear fit should be very high without noise
    coeffs = np.polyfit(x[mask], y[mask], 1)
    y_hat = np.polyval(coeffs, x[mask])
    ss_res = np.sum((y[mask] - y_hat) ** 2)
    ss_tot = np.sum((y[mask] - y[mask].mean()) ** 2)
    r2 = 1.0 - ss_res / ss_tot
    assert r2 > 0.999


def test_patlak_dispersion_grows_with_noise() -> None:
    t, cp, t_mid, ct_frames, _, starts, ends = _simulate_mean_case()
    rng = np.random.default_rng(42)

    def std_for(sc: float, n: int = 200) -> float:
        estimates = []
        for _ in range(n):
            noisy = add_noise(ct_frames, starts, ends, sc=sc, rng=rng)
            ki_hat, _ = patlak(t_mid, noisy, t, cp, t_star=20.0)
            estimates.append(ki_hat)
        return float(np.std(estimates))

    assert std_for(1.0) > std_for(0.1)
