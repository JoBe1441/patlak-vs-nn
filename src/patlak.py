"""Patlak graphical analysis for irreversible tracer uptake."""

from __future__ import annotations

import numpy as np
from scipy.integrate import cumulative_trapezoid


def patlak_xy(
    t_mid: np.ndarray,
    ct: np.ndarray,
    t_fine: np.ndarray,
    cp_fine: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Build Patlak coordinates (x, y) for all frames.

    x = ∫Cp / Cp(t),  y = CT(t) / Cp(t)

    The plasma integral is computed on the fine grid (so the early peak is
    preserved) and then interpolated to frame mid-times.
    """
    int_cp = cumulative_trapezoid(cp_fine, t_fine, initial=0.0)
    cp_m = np.interp(t_mid, t_fine, cp_fine)
    if np.any(cp_m <= 0):
        raise ValueError("Cp at frame mid-times must be positive for Patlak division")
    x = np.interp(t_mid, t_fine, int_cp) / cp_m
    y = ct / cp_m
    return x, y


def patlak(
    t_mid: np.ndarray,
    ct: np.ndarray,
    t_fine: np.ndarray,
    cp_fine: np.ndarray,
    t_star: float = 20.0,
) -> tuple[float, float]:
    """Estimate (Ki, V0) by linear Patlak regression for t >= t_star.

    Returns
    -------
    Ki, V0 :
        Slope and intercept of the Patlak line.
    """
    x, y = patlak_xy(t_mid, ct, t_fine, cp_fine)
    mask = t_mid >= t_star
    if np.count_nonzero(mask) < 2:
        raise ValueError(f"Need at least two frames with t_mid >= t_star={t_star}")
    Ki, V0 = np.polyfit(x[mask], y[mask], 1)
    return float(Ki), float(V0)
