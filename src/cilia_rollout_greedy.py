"""Roll out the greedy (argmax Q) policy from an initial coefficient vector."""

import numpy as np

from coeffs_to_curve_cheb import coeffs_to_curve_cheb, CurveOutput
from cilia_reward_forward import cilia_reward_forward, RewardInfo
from cilia_state_index import cilia_state_index
from cilia_step import cilia_step


def cilia_rollout_greedy(
    Q: np.ndarray,
    c0: np.ndarray,
    H: int,
    cmin: int,
    cmax: int,
    L: float,
    Npts: int,
    params: dict,
) -> tuple[np.ndarray, np.ndarray, CurveOutput, RewardInfo]:
    """Execute a greedy rollout.

    Parameters
    ----------
    Q : ndarray, shape (S, A)
        Learned Q-table.
    c0 : array-like, shape (3,)
        Initial coefficients.
    H : int
        Episode horizon.
    cmin, cmax : int
        Coefficient bounds.
    L, Npts : float, int
        Curve parameters.
    params : dict
        Environment / reward parameters.

    Returns
    -------
    trajC : ndarray, shape (3, T+1)
        Coefficient trajectory (columns are time steps).
    trajR : ndarray, shape (T,)
        Reward at each step.
    final_out : CurveOutput
        Curve data for the final shape.
    final_info : RewardInfo
        Reward diagnostics for the final shape.
    """
    c = np.asarray(c0, dtype=int).ravel().copy()
    s = cilia_state_index(c, cmin, cmax)

    trajC = np.zeros((3, H + 1), dtype=int)
    trajC[:, 0] = c

    trajR = np.zeros(H)

    t_end = H  # will be updated if episode terminates early
    for t in range(H):
        a = int(np.argmax(Q[s, :]))
        s2, r, done, c = cilia_step(s, a, c, cmin, cmax, L, Npts, params, t, H)

        trajC[:, t + 1] = c
        trajR[t] = r

        s = s2
        if done:
            t_end = t + 1
            break

    final_out = coeffs_to_curve_cheb(c, L, Npts, params["theta0"], np.array([0.0, 0.0]))
    _, final_info = cilia_reward_forward(final_out, params)

    # Trim unused tail if ended early
    trajC = trajC[:, : t_end + 1]
    trajR = trajR[:t_end]

    return trajC, trajR, final_out, final_info
