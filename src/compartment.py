"""Two-tissue compartment model (2TCM) for FDG kinetics."""

from __future__ import annotations

import numpy as np


def ki_true(K1: float, k2: float, k3: float) -> float:
    """Net influx rate Ki = K1 * k3 / (k2 + k3) [1/min]."""
    return K1 * k3 / (k2 + k3)


def impulse_response(
    t: np.ndarray,
    K1: float,
    k2: float,
    k3: float,
    k4: float = 0.0,
) -> np.ndarray:
    """Tissue impulse response h(t) of the 2TCM."""
    if k4 == 0.0:
        # Irreversible FDG: a1 = 0, a2 = k2 + k3
        # Limit k2 = k3 = 0 => pure accumulation, h(t) = K1
        if k2 + k3 == 0.0:
            return np.full_like(t, K1, dtype=float)
        return (K1 / (k2 + k3)) * (k3 + k2 * np.exp(-(k2 + k3) * t))

    s = k2 + k3 + k4
    d = np.sqrt(s**2 - 4.0 * k2 * k4)
    a1, a2 = (s - d) / 2.0, (s + d) / 2.0
    return (K1 / (a2 - a1)) * (
        (k3 + k4 - a1) * np.exp(-a1 * t) + (a2 - k3 - k4) * np.exp(-a2 * t)
    )


def tissue_tac(
    t: np.ndarray,
    cp: np.ndarray,
    K1: float,
    k2: float,
    k3: float,
    k4: float = 0.0,
    vb: float = 0.0,
) -> np.ndarray:
    """Simulate tissue TAC CT(t) by convolving Cp with the 2TCM impulse response.

    Parameters
    ----------
    t, cp:
        Fine, uniformly spaced time grid (minutes) and plasma input on that grid.
        Use dt <= 0.01 min so the early peak is resolved.
    K1, k2, k3, k4:
        Kinetic rate constants. FDG is typically irreversible (k4 = 0).
    vb:
        Optional blood-volume fraction mixed into the observed tissue curve.
    """
    if t.ndim != 1 or cp.ndim != 1 or t.shape != cp.shape:
        raise ValueError("t and cp must be 1-D arrays of equal length")
    if len(t) < 2:
        raise ValueError("t must contain at least two samples")

    dt = float(t[1] - t[0])
    h = impulse_response(t, K1, k2, k3, k4=k4)
    ct = np.convolve(cp, h)[: len(t)] * dt
    return (1.0 - vb) * ct + vb * cp
