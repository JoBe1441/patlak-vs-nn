"""Feng plasma input function for FDG simulation."""

from __future__ import annotations

from typing import Mapping

import numpy as np

# Feng et al. 1993, values as used in EJNMMI Physics 2024
# A in µCi/mL (A1 historically listed as µCi/mL; A1*t supplies the rise),
# lambda in 1/min (negative => decay).
FENG: dict[str, float] = dict(
    A1=851.1,
    A2=21.88,
    A3=20.81,
    l1=-4.134,
    l2=-0.1191,
    l3=-0.01043,
)


def feng_input(
    t: np.ndarray,
    p: Mapping[str, float] | None = None,
    tau: float = 0.0,
) -> np.ndarray:
    """Plasma input function Cp(t) with t in minutes.

    Returns 0 before the arrival time ``tau``.
    """
    params = FENG if p is None else p
    s = np.clip(t - tau, 0.0, None)
    cp = (
        (params["A1"] * s - params["A2"] - params["A3"]) * np.exp(params["l1"] * s)
        + params["A2"] * np.exp(params["l2"] * s)
        + params["A3"] * np.exp(params["l3"] * s)
    )
    return np.where(t >= tau, cp, 0.0)
