"""Chebyshev curvature basis -> 2D inextensible curve.

xi = 2*s/L - 1  in [-1, 1]
kappa(s) = (1 - xi) * sum_{n=0}^{N-1} c_n T_n(xi)
=> kappa(L) = 0 because xi(L) = 1.

theta'(s) = kappa(s);  x'(s) = cos(theta);  y'(s) = sin(theta)
"""

from dataclasses import dataclass, field
import numpy as np
from scipy.integrate import cumulative_trapezoid


@dataclass
class CurveChecks:
    kappa_at_L: float
    mean_speed: float
    max_speed_dev: float


@dataclass
class CurveMeta:
    L: float
    N: int
    Npts: int
    theta0: float
    r0: np.ndarray


@dataclass
class CurveOutput:
    s: np.ndarray
    xi: np.ndarray
    kappa: np.ndarray
    theta: np.ndarray
    x: np.ndarray
    y: np.ndarray
    tip: np.ndarray
    checks: CurveChecks = field(default_factory=lambda: None)
    meta: CurveMeta = field(default_factory=lambda: None)


def coeffs_to_curve_cheb(
    c: np.ndarray,
    L: float,
    Npts: int,
    theta0: float = 0.0,
    r0: np.ndarray | None = None,
) -> CurveOutput:
    """Reconstruct a 2-D inextensible curve from Chebyshev curvature coefficients.

    Parameters
    ----------
    c : array-like, shape (N,)
        Chebyshev curvature coefficients.
    L : float
        Total arc length.
    Npts : int
        Number of discretisation points along the curve.
    theta0 : float, optional
        Clamped angle at the base (default 0).
    r0 : array-like, shape (2,), optional
        Base position [x0, y0] (default [0, 0]).

    Returns
    -------
    CurveOutput
        Dataclass containing all curve data and diagnostics.
    """
    if r0 is None:
        r0 = np.array([0.0, 0.0])
    r0 = np.asarray(r0, dtype=float).ravel()

    c = np.asarray(c, dtype=float).ravel()
    N = len(c)

    s = np.linspace(0, L, Npts)
    xi = 2 * s / L - 1

    # Chebyshev series  S(xi) = sum_n c_n T_n(xi)
    S = np.zeros(Npts)
    T_nm1 = np.ones(Npts)       # T_0
    S += c[0] * T_nm1

    if N >= 2:
        T_n = xi.copy()         # T_1
        S += c[1] * T_n

        for n in range(2, N):   # T_2 .. T_{N-1}
            T_np1 = 2 * xi * T_n - T_nm1
            S += c[n] * T_np1
            T_nm1 = T_n
            T_n = T_np1

    kappa = (1 - xi) * S

    # Integrate curvature -> tangent angle
    theta_integral = cumulative_trapezoid(kappa, s, initial=0)
    theta = theta0 + theta_integral

    dx = np.cos(theta)
    dy = np.sin(theta)

    x = r0[0] + cumulative_trapezoid(dx, s, initial=0)
    y = r0[1] + cumulative_trapezoid(dy, s, initial=0)

    speed = np.sqrt(dx**2 + dy**2)

    checks = CurveChecks(
        kappa_at_L=kappa[-1],
        mean_speed=float(np.mean(speed)),
        max_speed_dev=float(np.max(np.abs(speed - 1))),
    )

    meta = CurveMeta(L=L, N=N, Npts=Npts, theta0=theta0, r0=r0)

    return CurveOutput(
        s=s,
        xi=xi,
        kappa=kappa,
        theta=theta,
        x=x,
        y=y,
        tip=np.array([x[-1], y[-1]]),
        checks=checks,
        meta=meta,
    )
