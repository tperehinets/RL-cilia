"""Apply one action to the coefficient vector and compute reward.

Terminal-reward design version WITH hard wall feasibility:
  - Episodes run up to H steps, unless the curve violates the wall constraint.
  - If minY < terminate_minY: terminate immediately with crash_penalty.
  - Otherwise: small step_cost each non-terminal step, terminal reward at t == H-1.
"""

import numpy as np

from coeffs_to_curve_cheb import coeffs_to_curve_cheb
from cilia_reward_forward import cilia_reward_forward
from cilia_state_index import cilia_state_index


def cilia_step(
    s: int,
    a: int,
    c: np.ndarray,
    cmin: int,
    cmax: int,
    L: float,
    Npts: int,
    params: dict,
    t: int,
    H: int,
) -> tuple[int, float, bool, np.ndarray]:
    """Take one environment step.

    Parameters
    ----------
    s : int
        Current flat state index (0-based).
    a : int
        Action index, 0-based: 0→c0+1, 1→c0-1, 2→c1+1, 3→c1-1, 4→c2+1, 5→c2-1.
    c : ndarray, shape (3,)
        Current coefficient vector (will be copied, not mutated in-place).
    cmin, cmax : int
        Coefficient bounds.
    L, Npts : float, int
        Curve discretisation parameters.
    params : dict
        Reward/environment parameters.
    t : int
        Current time step within the episode (0-based).
    H : int
        Episode horizon (total number of steps).

    Returns
    -------
    s2 : int
        Next state index.
    r : float
        Reward for this transition.
    done : bool
        True if the episode terminates after this step.
    c_new : ndarray
        Updated coefficient vector.
    """
    c = np.array(c, dtype=int)

    # Decode action: 6 actions = +/- on each coefficient
    # 0: c0+=1, 1: c0-=1, 2: c1+=1, 3: c1-=1, 4: c2+=1, 5: c2-=1
    idx = a // 2          # 0, 1, or 2
    sgn = 1 if a % 2 == 0 else -1

    # Apply update + clip
    c[idx] = c[idx] + sgn
    c[idx] = int(np.clip(c[idx], cmin, cmax))

    # Build curve and compute full objective + diagnostics
    out = coeffs_to_curve_cheb(c, L, Npts, params["theta0"], np.array([0.0, 0.0]))
    r_full, info = cilia_reward_forward(out, params)

    # ---- Hard wall feasibility (terminate on violation) ----
    # (Commented out in original MATLAB — kept here for reference)
    # if info.minY < params["terminate_minY"]:
    #     done = True
    #     r = params["crash_penalty"]
    #     s2 = cilia_state_index(c, cmin, cmax)
    #     return s2, r, done, c

    # Episode ends after H steps (t is 0-based, so last step is t == H-1)
    done = (t >= H - 1)

    # Reward: terminal objective + small per-step cost
    if done:
        r = r_full
    else:
        r = -params["step_cost"]

    # Next state index
    s2 = cilia_state_index(c, cmin, cmax)

    return s2, float(r), done, c
