#!/usr/bin/env python3
"""Cilia Task A: Tabular Q-learning over 3 Chebyshev curvature coefficients.

Task A (Side Sweep): maximise lateral sweep of the filament.
  Objective:       span = max_s x(s) - min_s x(s)
  Constraint:      discourage wall crossings y(s) < 0 via soft penalty
  Regularisation:  penalise bending energy ∫ κ(s)² ds

State:   integer coefficient triple c = [c0, c1, c2], each in [-4, 4]
Action:  +/- 1 step on one coefficient (6 actions)

Requires the ``src/`` package (sibling directory).
"""

import sys
import os

# Ensure ``src/`` is importable
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import matplotlib.pyplot as plt

from coeffs_to_curve_cheb import coeffs_to_curve_cheb
from cilia_reward_forward import cilia_reward_forward
from cilia_state_index import cilia_state_index
from cilia_step import cilia_step
from cilia_plotting import (
    cilia_plot_best_shape,
    cilia_plot_shape,
    cilia_plot_coeff_trajectory,
    cilia_plot_value_slice,
)

# ── Reproducibility ──────────────────────────────────────────────────────
np.random.seed(0)

# ── Geometry / curve model ───────────────────────────────────────────────
L = 1.0
Npts = 400
N = 3  # number of coefficients (fixed at 3 here)
theta0 = np.pi / 2

# ── Coefficient grid ────────────────────────────────────────────────────
cmin = -4
cmax = 4
vals = np.arange(cmin, cmax + 1)
nVals = len(vals)          # 9
S = nVals ** 3             # 729 states
A = 6                      # +/- on each of 3 coeffs

# ── RL hyper-parameters ─────────────────────────────────────────────────
N_EPISODES = 10_000
H = 25                     # steps per episode (coefficient updates)

alpha0 = 0.40
alphaMin = 0.05
gamma = 1.0                # terminal-only reward

eps0 = 0.50
epsMin = 0.01

alpha_decay = 0.995
eps_decay = 0.999           # SLOWER exploration decay (important for sparse terminal reward)

# ── Reward weights ──────────────────────────────────────────────────────
params = {
    "wx":              1.0,     # reward on span = max(x) - min(x)
    "wb":              0.05,    # bending penalty weight
    "ww":              1.0,     # wall penalty weight multiplier
    "mu_wall":         800.0,   # wall penalty strength
    "theta0":          theta0,  # clamped angle at wall y = 0
    "step_cost":       0.01,    # per-step cost to discourage bouncing
    "terminate_minY":  -1e-6,   # effectively y >= 0
    "crash_penalty":   -100.0,
}

# ── Initialise Q-table ──────────────────────────────────────────────────
Q = np.zeros((S, A))

# Track learning
ep_return = np.zeros(N_EPISODES)

# Track "best by span" (main objective)
bestSpan = -np.inf
bestC_bySpan = np.array([0, 0, 0], dtype=int)

# (Optional) also track best by one-step reward value
bestR = -np.inf
bestC_byR = np.array([0, 0, 0], dtype=int)

# ── Training ─────────────────────────────────────────────────────────────
for ep in range(N_EPISODES):
    alpha = max(alphaMin, alpha0 * alpha_decay ** ep)
    eps = max(epsMin, eps0 * eps_decay ** ep)

    c = np.array([0, 0, 0], dtype=int)  # start at straight filament
    s = cilia_state_index(c, cmin, cmax)

    G = 0.0

    for t in range(H):
        # Epsilon-greedy action
        if np.random.rand() < eps:
            a = np.random.randint(A)
        else:
            a = int(np.argmax(Q[s, :]))

        # Step (terminal-only reward inside cilia_step)
        s2, r, done, c = cilia_step(s, a, c, cmin, cmax, L, Npts, params, t, H)

        # Q-learning update (terminal-aware)
        if done:
            td_target = r                           # no bootstrap at terminal
        else:
            td_target = r + gamma * np.max(Q[s2, :])

        Q[s, a] = Q[s, a] + alpha * (td_target - Q[s, a])

        s = s2
        G += r

        if done:
            break

    # Evaluate current final shape (after episode ends)
    out_final = coeffs_to_curve_cheb(c, L, Npts, params["theta0"], np.array([0.0, 0.0]))
    r_final, info_final = cilia_reward_forward(out_final, params)

    # Track best FEASIBLE by span (main objective)
    if info_final.minY >= params["terminate_minY"]:
        if info_final.span > bestSpan:
            bestSpan = info_final.span
            bestC_bySpan = c.copy()

    # (Optional) track best FEASIBLE by one-step reward
    if info_final.minY >= 1e-6:
        if r_final > bestR:
            bestR = r_final
            bestC_byR = c.copy()

    ep_return[ep] = G

    if (ep + 1) % 200 == 0:
        recent = ep_return[max(0, ep - 199) : ep + 1]
        print(
            f"Ep {ep + 1:5d} | avg return(200): {np.mean(recent):+.3f} | "
            f"eps={eps:.3f} | alpha={alpha:.3f} | "
            f"last span={info_final.span:.3f} | last minY={info_final.minY:.3f}"
        )

print("Training done.")

# Plot best shape found (by span)
cilia_plot_best_shape(bestC_bySpan, bestSpan, L, Npts, params)

# ── Evaluate greedy policy from start state ──────────────────────────────
c = np.array([0, 0, 0], dtype=int)
s = cilia_state_index(c, cmin, cmax)

trajC = np.zeros((3, H + 1), dtype=int)
trajC[:, 0] = c

trajR = np.zeros(H)

t_final = H
for t in range(H):
    a = int(np.argmax(Q[s, :]))
    s2, r, done, c = cilia_step(s, a, c, cmin, cmax, L, Npts, params, t, H)

    trajC[:, t + 1] = c
    trajR[t] = r

    s = s2
    if done:
        t_final = t + 1
        break

print("\nGreedy rollout coefficients (columns):")
print(trajC[:, : t_final + 1])

# ── Plot learning curve ─────────────────────────────────────────────────
fig, ax = plt.subplots()
ax.plot(ep_return, linewidth=1)
ax.set_xlabel("Episode")
ax.set_ylabel("Return")
ax.set_title("Cilia Task A: Episode return (terminal reward)")

# ── Plot the final greedy shape ──────────────────────────────────────────
out = coeffs_to_curve_cheb(c, L, Npts, params["theta0"], np.array([0.0, 0.0]))
_, info = cilia_reward_forward(out, params)

fig, ax = plt.subplots()
cilia_plot_shape(out, ax=ax)
ax.set_title(
    f"Greedy final shape | c=[{c[0]},{c[1]},{c[2]}], "
    f"span={info.span:.3f}, minY={info.minY:.3f}"
)

# ── Show curvature ──────────────────────────────────────────────────────
fig, ax = plt.subplots()
ax.plot(out.s, out.kappa, linewidth=2)
ax.grid(True)
ax.set_xlabel("s")
ax.set_ylabel(r"$\kappa(s)$")
ax.set_title("Curvature of greedy final shape")

# ── Plot value slice ─────────────────────────────────────────────────────
cilia_plot_value_slice(Q, cmin, cmax, 0)  # slice at c2 = 0

# ── Plot coefficient trajectory ──────────────────────────────────────────
cilia_plot_coeff_trajectory(trajC[:, : t_final + 1])

plt.show()
