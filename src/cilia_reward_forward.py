"""Task A reward: maximise lateral span of the filament.

Main objective
    span = max_s x(s) - min_s x(s)

Reward
    R = wx*span - wb*Ebend - ww*Pwall

Penalties
    Ebend = integral kappa(s)^2 ds
    Pwall = mu_wall * integral max(0, -y(s))^2 ds
"""

from dataclasses import dataclass
import numpy as np

from coeffs_to_curve_cheb import CurveOutput


@dataclass
class RewardInfo:
    span: float
    xMin: float
    xMax: float
    xL: float
    yL: float
    Ebend: float
    Pwall: float
    minY: float


def cilia_reward_forward(out: CurveOutput, params: dict) -> tuple[float, RewardInfo]:
    """Compute the Task-A reward and diagnostic info.

    Parameters
    ----------
    out : CurveOutput
        Output from ``coeffs_to_curve_cheb``.
    params : dict
        Must contain keys ``wx``, ``wb``, ``ww``, ``mu_wall``.

    Returns
    -------
    R : float
        Scalar reward.
    info : RewardInfo
        Diagnostic quantities for logging / plotting.
    """
    s = out.s
    x = out.x
    y = out.y
    kappa = out.kappa

    # Wall penalty: quadratic hinge on y < 0
    yneg = np.maximum(0.0, -y)
    Pwall = params["mu_wall"] * np.trapezoid(yneg**2, s)

    # Bending energy
    Ebend = np.trapezoid(kappa**2, s)

    # Side-sweep objective
    span = float(np.max(x) - np.min(x))

    R = params["wx"] * span - params["wb"] * Ebend - params["ww"] * Pwall

    info = RewardInfo(
        span=span,
        xMin=float(np.min(x)),
        xMax=float(np.max(x)),
        xL=float(x[-1]),
        yL=float(y[-1]),
        Ebend=float(Ebend),
        Pwall=float(Pwall),
        minY=float(np.min(y)),
    )

    return float(R), info
