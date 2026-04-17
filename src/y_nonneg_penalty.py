"""Penalise y(s) < 0 via a quadratic hinge."""

import numpy as np


def y_nonneg_penalty(
    s: np.ndarray,
    y: np.ndarray,
    mu: float,
    tol: float = 0.0,
) -> tuple[float, bool]:
    """Compute a quadratic penalty for negative y values.

    Parameters
    ----------
    s : ndarray
        Arc-length coordinate.
    y : ndarray
        y-coordinates of the curve.
    mu : float
        Penalty strength.
    tol : float, optional
        Tolerance below which y is penalised (default 0).

    Returns
    -------
    P : float
        Penalty value.
    violated : bool
        True if any y < tol.
    """
    yneg = np.maximum(0.0, -(y - tol))
    P = mu * np.trapezoid(yneg**2, s)
    violated = bool(np.any(y < tol))
    return float(P), violated
