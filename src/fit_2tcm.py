"""Nonlinear 2TCM fit as an independent check of Patlak Ki values."""

from __future__ import annotations

import numpy as np
from scipy.optimize import curve_fit
from scipy.signal import lfilter

from .compartment import ki_true
from .dataset import PARAM_MEAN
from .frames import frame_average
from .noise import noise_sd


def fit_2tcm(
    ct: np.ndarray,
    t: np.ndarray,
    cp: np.ndarray,
    starts: np.ndarray,
    ends: np.ndarray,
) -> np.ndarray:
    """Fit (K1, k2, k3) of the irreversible 2TCM to one frame-averaged TAC.

    Two passes: first weighted by frame duration and decay only, then with the
    Wu-Carson SD of the first fitted curve. Returns NaN if the fit fails.
    """
    dt = float(t[1] - t[0])
    cp_sum = np.cumsum(cp)

    def model(_, K1, k2, k3):
        beta = k2 + k3
        exp_part = lfilter([1.0], [1.0, -np.exp(-beta * dt)], cp)
        curve = K1 / beta * dt * (k3 * cp_sum + k2 * exp_part)
        return frame_average(t, curve, starts, ends)

    p = PARAM_MEAN
    sd = noise_sd(np.ones_like(starts), starts, ends)
    try:
        for _ in range(2):
            p, _ = curve_fit(
                model, starts, ct, p0=p, sigma=sd, bounds=(1e-6, 10.0), x_scale=PARAM_MEAN
            )
            sd = noise_sd(model(None, *p), starts, ends)
    except RuntimeError:
        return np.full(3, np.nan)
    return p


def ki_from_fit(ct, t, cp, starts, ends) -> float:
    """Ki [1/min] from the nonlinear 2TCM fit."""
    return float(ki_true(*fit_2tcm(ct, t, cp, starts, ends)))
