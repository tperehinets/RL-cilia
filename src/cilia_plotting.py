"""Plotting helpers for cilia Q-learning visualisation.

Combines the functionality of:
  cilia_plot_shape.m
  cilia_plot_best_shape.m
  cilia_plot_coeff_trajectory.m
  cilia_plot_value_slice.m
  cilia_gallery_shapes.m
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 (used by projection='3d')

from coeffs_to_curve_cheb import coeffs_to_curve_cheb, CurveOutput
from cilia_reward_forward import cilia_reward_forward
from cilia_state_index import cilia_state_index


# ---------------------------------------------------------------------------
# Single-shape helpers
# ---------------------------------------------------------------------------

def cilia_plot_shape(out: CurveOutput, ax=None):
    """Plot the centreline and the wall y = 0."""
    if ax is None:
        _, ax = plt.subplots()

    ax.plot(out.x, out.y, linewidth=2, label="centreline")
    ax.axhline(0, linestyle="--", color="grey", label="wall y=0")
    ax.plot(out.x[0], out.y[0], "ko", markersize=6, label="base")
    ax.plot(out.x[-1], out.y[-1], "ro", markersize=6, label="tip")
    ax.set_aspect("equal")
    ax.grid(True)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.legend(loc="best")
    return ax


def cilia_plot_best_shape(bestC, bestSpan_stored, L, Npts, params):
    """Reconstruct and plot the best shape found during training."""
    out = coeffs_to_curve_cheb(bestC, L, Npts, params["theta0"], np.array([0.0, 0.0]))
    _, info = cilia_reward_forward(out, params)

    fig, ax = plt.subplots()
    cilia_plot_shape(out, ax=ax)
    ax.set_title(
        f"Best by span | c=[{bestC[0]},{bestC[1]},{bestC[2]}] | "
        f"span={info.span:.3f} (stored={bestSpan_stored:.3f}) | minY={info.minY:.3f}"
    )
    return fig, ax


# ---------------------------------------------------------------------------
# Coefficient-trajectory visualisation
# ---------------------------------------------------------------------------

def cilia_plot_coeff_trajectory(trajC):
    """3-D scatter/line of the greedy rollout in coefficient space."""
    fig = plt.figure()
    ax = fig.add_subplot(111, projection="3d")
    ax.plot(trajC[0, :], trajC[1, :], trajC[2, :], "-o", linewidth=2)
    ax.set_xlabel("c0")
    ax.set_ylabel("c1")
    ax.set_zlabel("c2")
    ax.set_title("Greedy rollout trajectory in coefficient space")
    return fig, ax


# ---------------------------------------------------------------------------
# Value-function slice
# ---------------------------------------------------------------------------

def _action_arrow(a: int):
    """Arrow direction in the (c0, c1) plane for each action."""
    arrows = {
        0: (+0.8, 0.0),   # c0+
        1: (-0.8, 0.0),   # c0-
        2: (0.0, +0.8),   # c1+
        3: (0.0, -0.8),   # c1-
    }
    return arrows.get(a, (0.0, 0.0))  # c2 actions invisible in this slice


def cilia_plot_value_slice(Q, cmin, cmax, fixed_c2):
    """Heatmap of V(s)=max_a Q(s,a) for fixed c2, varying (c0, c1).

    Overlays greedy-action arrows.
    """
    vals = np.arange(cmin, cmax + 1)
    nVals = len(vals)

    V = np.zeros((nVals, nVals))
    Astar = np.zeros((nVals, nVals), dtype=int)

    for i1, c1 in enumerate(vals):
        for i0, c0 in enumerate(vals):
            s = cilia_state_index(np.array([c0, c1, fixed_c2]), cmin, cmax)
            q_row = Q[s, :]
            Astar[i1, i0] = int(np.argmax(q_row))
            V[i1, i0] = q_row[Astar[i1, i0]]

    fig, ax = plt.subplots()
    im = ax.imshow(
        V,
        origin="lower",
        extent=[vals[0] - 0.5, vals[-1] + 0.5, vals[0] - 0.5, vals[-1] + 0.5],
        aspect="equal",
    )
    fig.colorbar(im, ax=ax)
    ax.set_xlabel("c0")
    ax.set_ylabel("c1")
    ax.set_title(f"Value slice: V(c0,c1 | c2={fixed_c2}) = max_a Q")

    # Overlay arrows
    for i1, c1_val in enumerate(vals):
        for i0, c0_val in enumerate(vals):
            u, v = _action_arrow(Astar[i1, i0])
            ax.quiver(c0_val, c1_val, u, v, scale=3, color="k", width=0.005)

    ax.grid(True)
    return fig, ax


# ---------------------------------------------------------------------------
# Shape gallery
# ---------------------------------------------------------------------------

def cilia_gallery_shapes(cmin, cmax, fixed_c2, L, Npts, params, vals_to_show=None):
    """Gallery of centrelines over a (c0, c1) grid at fixed c2."""
    if vals_to_show is None:
        vals_to_show = np.arange(cmin, cmax + 1)
    vals = np.asarray(vals_to_show).ravel()
    n = len(vals)

    fig, axes = plt.subplots(n, n, figsize=(2.5 * n, 2.5 * n))
    fig.suptitle(
        f"Shape gallery at fixed c2={fixed_c2} "
        r"(Chebyshev curvature, free tip $\kappa(L)=0$)",
        fontsize=12,
    )

    xMin, xMax = 0.0, 1.2 * L
    yMin, yMax = -0.2 * L, 1.2 * L

    for i1, c1_val in enumerate(vals):
        for i0, c0_val in enumerate(vals):
            c = np.array([c0_val, c1_val, fixed_c2])
            out = coeffs_to_curve_cheb(c, L, Npts, params["theta0"], np.array([0.0, 0.0]))
            _, info = cilia_reward_forward(out, params)

            ax = axes[i1, i0] if n > 1 else axes
            ax.plot(out.x, out.y, linewidth=1)
            ax.axhline(0, linestyle=":", color="grey")
            ax.plot(out.x[0], out.y[0], "ko", markersize=3)
            ax.plot(out.x[-1], out.y[-1], "ro", markersize=3)
            ax.set_aspect("equal")
            ax.set_xlim(xMin, xMax)
            ax.set_ylim(yMin, yMax)
            ax.grid(True)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(
                f"c0={c0_val},c1={c1_val}\nspan={info.span:.2f}, minY={info.minY:.2f}",
                fontsize=7,
            )

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    return fig
