"""The running examples of Section 2.5, as functions of the parameters.

The figures in Section 5 are about estimating parameters, so they need the
same model at many different parameter values.  Building one here keeps
the figure scripts about the figure.
"""

from __future__ import annotations

import numpy as np

from lgssm import LGSSM

__all__ = ["local_level", "drifting_object", "DRIFT_1D", "DRIFT_2D"]

# Known per-step displacement u, as in equation (2.4).
DRIFT_1D = np.array([0.2])
DRIFT_2D = np.array([0.5, 0.3])


def local_level(q: float, r: float) -> LGSSM:
    """The drifting object of Section 2.5 in one dimension.

    x_t = x_{t-1} + u + q_t,  y_t = x_t + r_t, with F = H = 1.  One
    dimension means Q and R are single numbers, so the whole parameter
    space is a plane and the likelihood surface over it can be drawn.
    """
    return LGSSM(
        F=np.eye(1),
        Q=np.array([[q]]),
        H=np.eye(1),
        R=np.array([[r]]),
        m0=np.zeros(1),
        P0=np.eye(1),
        u=DRIFT_1D,
    )


def drifting_object(Q: np.ndarray, R: np.ndarray) -> LGSSM:
    """The drifting object of Section 2.5 as written: d = k = 2, F = H = I."""
    return LGSSM(
        F=np.eye(2),
        Q=np.asarray(Q, dtype=float),
        H=np.eye(2),
        R=np.asarray(R, dtype=float),
        m0=np.zeros(2),
        P0=np.eye(2),
        u=DRIFT_2D,
    )
