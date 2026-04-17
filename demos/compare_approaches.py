#!/usr/bin/env python3
"""Compare five RL / search approaches on Cilia Task A.

Approaches
----------
1. Random (ε-greedy, no learning)   – pure random baseline
2. Pure Q-learning (ε = 0)          – Q-learning with NO exploration
3. Q-learning + ε-greedy            – standard Q-learning with decaying ε  [current]
4. Greedy local search (myopic)     – pick best immediate reward at each step
5. SARSA + ε-greedy (TD learning)   – on-policy TD control with decaying ε

All approaches use the same hyper-parameters, seed, and horizon.
Plots are saved to  ``results/``  and a summary JSON is dumped.
"""

import sys, os, json, time

# ── Setup paths ──────────────────────────────────────────────────────────
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import matplotlib
matplotlib.use("Agg")              # headless – save to file only
import matplotlib.pyplot as plt

from coeffs_to_curve_cheb import coeffs_to_curve_cheb
from cilia_reward_forward import cilia_reward_forward
from cilia_state_index import cilia_state_index
from cilia_step import cilia_step
from cilia_plotting import (
    cilia_plot_shape,
    cilia_plot_value_slice,
    cilia_plot_coeff_trajectory,
)

# ── Output directory ─────────────────────────────────────────────────────
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


# ═══════════════════════════════════════════════════════════════════════════
# Shared configuration
# ═══════════════════════════════════════════════════════════════════════════

L       = 1.0
Npts    = 400
theta0  = np.pi / 2

cmin, cmax = -4, 4
nVals = cmax - cmin + 1          # 9
S     = nVals ** 3               # 729  states
A     = 6                        # actions

N_EPISODES = 10_000
H          = 25                  # episode horizon

alpha0     = 0.40
alphaMin   = 0.05
gamma      = 1.0
eps0       = 0.50
epsMin     = 0.01
alpha_decay = 0.995
eps_decay   = 0.999

params = {
    "wx":             1.0,
    "wb":             0.05,
    "ww":             1.0,
    "mu_wall":        800.0,
    "theta0":         theta0,
    "step_cost":      0.01,
    "terminate_minY": -1e-6,
    "crash_penalty":  -100.0,
}


# ═══════════════════════════════════════════════════════════════════════════
# Helper: evaluate all 6 actions and return immediate rewards
# ═══════════════════════════════════════════════════════════════════════════

def evaluate_all_actions(c, cmin, cmax, L, Npts, params):
    """Return reward for each of the 6 possible next shapes (full reward, not step-cost)."""
    rewards = np.zeros(A)
    next_cs = []
    for a in range(A):
        c_try = np.array(c, dtype=int)
        idx = a // 2
        sgn = 1 if a % 2 == 0 else -1
        c_try[idx] = int(np.clip(c_try[idx] + sgn, cmin, cmax))
        out = coeffs_to_curve_cheb(c_try, L, Npts, params["theta0"], np.array([0.0, 0.0]))
        r_full, _ = cilia_reward_forward(out, params)
        rewards[a] = r_full
        next_cs.append(c_try)
    return rewards, next_cs


# ═══════════════════════════════════════════════════════════════════════════
# Approach 1 – Random baseline (ε-greedy, no learning)
# ═══════════════════════════════════════════════════════════════════════════

def run_random_baseline(seed=0):
    """Every step is a uniformly random action.  No Q-table, no learning."""
    np.random.seed(seed)
    ep_return  = np.zeros(N_EPISODES)
    best_span  = -np.inf
    best_c     = np.array([0, 0, 0], dtype=int)
    span_history = np.zeros(N_EPISODES)

    for ep in range(N_EPISODES):
        c = np.array([0, 0, 0], dtype=int)
        s = cilia_state_index(c, cmin, cmax)
        G = 0.0
        for t in range(H):
            a = np.random.randint(A)
            s2, r, done, c = cilia_step(s, a, c, cmin, cmax, L, Npts, params, t, H)
            s = s2; G += r
            if done: break
        out = coeffs_to_curve_cheb(c, L, Npts, theta0, np.array([0.0, 0.0]))
        _, info = cilia_reward_forward(out, params)
        if info.minY >= params["terminate_minY"] and info.span > best_span:
            best_span = info.span; best_c = c.copy()
        ep_return[ep] = G
        span_history[ep] = info.span

    return dict(ep_return=ep_return, best_span=best_span, best_c=best_c,
                Q=None, span_history=span_history)


# ═══════════════════════════════════════════════════════════════════════════
# Approach 2 – Pure Q-learning (ε = 0, no exploration)
# ═══════════════════════════════════════════════════════════════════════════

def run_qlearning_greedy(seed=0):
    """Q-learning with ε = 0 at all times (purely greedy action selection)."""
    np.random.seed(seed)
    Q = np.zeros((S, A))
    ep_return  = np.zeros(N_EPISODES)
    best_span  = -np.inf
    best_c     = np.array([0, 0, 0], dtype=int)
    span_history = np.zeros(N_EPISODES)

    for ep in range(N_EPISODES):
        alpha = max(alphaMin, alpha0 * alpha_decay ** ep)
        c = np.array([0, 0, 0], dtype=int)
        s = cilia_state_index(c, cmin, cmax)
        G = 0.0
        for t in range(H):
            a = int(np.argmax(Q[s, :]))          # ALWAYS greedy
            s2, r, done, c = cilia_step(s, a, c, cmin, cmax, L, Npts, params, t, H)
            td_target = r if done else r + gamma * np.max(Q[s2, :])
            Q[s, a] += alpha * (td_target - Q[s, a])
            s = s2; G += r
            if done: break
        out = coeffs_to_curve_cheb(c, L, Npts, theta0, np.array([0.0, 0.0]))
        _, info = cilia_reward_forward(out, params)
        if info.minY >= params["terminate_minY"] and info.span > best_span:
            best_span = info.span; best_c = c.copy()
        ep_return[ep] = G
        span_history[ep] = info.span

    return dict(ep_return=ep_return, best_span=best_span, best_c=best_c,
                Q=Q, span_history=span_history)


# ═══════════════════════════════════════════════════════════════════════════
# Approach 3 – Q-learning + ε-greedy (standard, decaying ε)
# ═══════════════════════════════════════════════════════════════════════════

def run_qlearning_epsgreedy(seed=0):
    """Standard Q-learning with decaying ε-greedy exploration."""
    np.random.seed(seed)
    Q = np.zeros((S, A))
    ep_return  = np.zeros(N_EPISODES)
    best_span  = -np.inf
    best_c     = np.array([0, 0, 0], dtype=int)
    span_history = np.zeros(N_EPISODES)

    for ep in range(N_EPISODES):
        alpha = max(alphaMin, alpha0 * alpha_decay ** ep)
        eps   = max(epsMin,   eps0   * eps_decay  ** ep)
        c = np.array([0, 0, 0], dtype=int)
        s = cilia_state_index(c, cmin, cmax)
        G = 0.0
        for t in range(H):
            if np.random.rand() < eps:
                a = np.random.randint(A)
            else:
                a = int(np.argmax(Q[s, :]))
            s2, r, done, c = cilia_step(s, a, c, cmin, cmax, L, Npts, params, t, H)
            td_target = r if done else r + gamma * np.max(Q[s2, :])
            Q[s, a] += alpha * (td_target - Q[s, a])
            s = s2; G += r
            if done: break
        out = coeffs_to_curve_cheb(c, L, Npts, theta0, np.array([0.0, 0.0]))
        _, info = cilia_reward_forward(out, params)
        if info.minY >= params["terminate_minY"] and info.span > best_span:
            best_span = info.span; best_c = c.copy()
        ep_return[ep] = G
        span_history[ep] = info.span

    return dict(ep_return=ep_return, best_span=best_span, best_c=best_c,
                Q=Q, span_history=span_history)


# ═══════════════════════════════════════════════════════════════════════════
# Approach 4 – Greedy local search  (myopic, no RL)
# ═══════════════════════════════════════════════════════════════════════════

def run_greedy_local(seed=0):
    """At each step, evaluate all 6 neighbours and pick the best immediate
    reward.  With probability ε (decaying), take a random action instead."""
    np.random.seed(seed)
    ep_return  = np.zeros(N_EPISODES)
    best_span  = -np.inf
    best_c     = np.array([0, 0, 0], dtype=int)
    span_history = np.zeros(N_EPISODES)

    for ep in range(N_EPISODES):
        eps = max(epsMin, eps0 * eps_decay ** ep)
        c = np.array([0, 0, 0], dtype=int)
        s = cilia_state_index(c, cmin, cmax)
        G = 0.0
        for t in range(H):
            if np.random.rand() < eps:
                a = np.random.randint(A)
            else:
                rews, _ = evaluate_all_actions(c, cmin, cmax, L, Npts, params)
                a = int(np.argmax(rews))
            s2, r, done, c = cilia_step(s, a, c, cmin, cmax, L, Npts, params, t, H)
            s = s2; G += r
            if done: break
        out = coeffs_to_curve_cheb(c, L, Npts, theta0, np.array([0.0, 0.0]))
        _, info = cilia_reward_forward(out, params)
        if info.minY >= params["terminate_minY"] and info.span > best_span:
            best_span = info.span; best_c = c.copy()
        ep_return[ep] = G
        span_history[ep] = info.span

    return dict(ep_return=ep_return, best_span=best_span, best_c=best_c,
                Q=None, span_history=span_history)


# ═══════════════════════════════════════════════════════════════════════════
# Approach 5 – SARSA + ε-greedy (on-policy TD learning)
# ═══════════════════════════════════════════════════════════════════════════

def run_sarsa_epsgreedy(seed=0):
    """SARSA (on-policy TD control) with decaying ε-greedy exploration.

    Unlike Q-learning, SARSA bootstraps from Q(s', a') where a' is the
    action actually chosen by the ε-greedy policy — not max_a Q(s', a).
    """
    np.random.seed(seed)
    Q = np.zeros((S, A))
    ep_return  = np.zeros(N_EPISODES)
    best_span  = -np.inf
    best_c     = np.array([0, 0, 0], dtype=int)
    span_history = np.zeros(N_EPISODES)

    def choose_action(state, eps):
        if np.random.rand() < eps:
            return np.random.randint(A)
        return int(np.argmax(Q[state, :]))

    for ep in range(N_EPISODES):
        alpha = max(alphaMin, alpha0 * alpha_decay ** ep)
        eps   = max(epsMin,   eps0   * eps_decay  ** ep)
        c = np.array([0, 0, 0], dtype=int)
        s = cilia_state_index(c, cmin, cmax)
        a = choose_action(s, eps)                    # choose first action
        G = 0.0
        for t in range(H):
            s2, r, done, c = cilia_step(s, a, c, cmin, cmax, L, Npts, params, t, H)
            if done:
                td_target = r                        # no bootstrap at terminal
            else:
                a2 = choose_action(s2, eps)           # choose NEXT action
                td_target = r + gamma * Q[s2, a2]     # SARSA: use Q(s', a')
            Q[s, a] += alpha * (td_target - Q[s, a])
            s = s2
            G += r
            if done:
                break
            a = a2                                    # carry forward
        out = coeffs_to_curve_cheb(c, L, Npts, theta0, np.array([0.0, 0.0]))
        _, info = cilia_reward_forward(out, params)
        if info.minY >= params["terminate_minY"] and info.span > best_span:
            best_span = info.span; best_c = c.copy()
        ep_return[ep] = G
        span_history[ep] = info.span

    return dict(ep_return=ep_return, best_span=best_span, best_c=best_c,
                Q=Q, span_history=span_history)


# ═══════════════════════════════════════════════════════════════════════════
# Greedy rollout helper (for approaches that have a Q-table)
# ═══════════════════════════════════════════════════════════════════════════

def greedy_rollout(Q):
    c = np.array([0, 0, 0], dtype=int)
    s = cilia_state_index(c, cmin, cmax)
    trajC = np.zeros((3, H + 1), dtype=int); trajC[:, 0] = c
    for t in range(H):
        a = int(np.argmax(Q[s, :]))
        s2, r, done, c = cilia_step(s, a, c, cmin, cmax, L, Npts, params, t, H)
        trajC[:, t + 1] = c; s = s2
        if done: break
    return trajC[:, : t + 2], c


# ═══════════════════════════════════════════════════════════════════════════
# Plotting helpers
# ═══════════════════════════════════════════════════════════════════════════

COLORS = {
    "Random":                "#888888",
    "Q-learning (ε=0)":      "#e74c3c",
    "Q-learning + ε-greedy": "#2ecc71",
    "Greedy local search":   "#3498db",
    "SARSA + ε-greedy":      "#9b59b6",
}


def smooth(x, w=200):
    """Running-mean smoother."""
    kernel = np.ones(w) / w
    return np.convolve(x, kernel, mode="valid")


def save_learning_curves(results):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # ── Episode return ──
    ax = axes[0]
    for name, res in results.items():
        s = smooth(res["ep_return"])
        ax.plot(s, label=name, color=COLORS[name], linewidth=1.5)
    ax.set_xlabel("Episode"); ax.set_ylabel("Return (200-episode avg)")
    ax.set_title("Training: Episode Return"); ax.legend(); ax.grid(True)

    # ── Span history ──
    ax = axes[1]
    for name, res in results.items():
        s = smooth(res["span_history"])
        ax.plot(s, label=name, color=COLORS[name], linewidth=1.5)
    ax.set_xlabel("Episode"); ax.set_ylabel("Span (200-episode avg)")
    ax.set_title("Training: Final-Shape Span"); ax.legend(); ax.grid(True)

    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "learning_curves.png"), dpi=150)
    plt.close(fig)


def save_final_shapes(results):
    fig, axes = plt.subplots(1, len(results), figsize=(5 * len(results), 5))
    for ax, (name, res) in zip(axes, results.items()):
        c = res["best_c"]
        out = coeffs_to_curve_cheb(c, L, Npts, theta0, np.array([0.0, 0.0]))
        _, info = cilia_reward_forward(out, params)
        cilia_plot_shape(out, ax=ax)
        ax.set_title(f"{name}\nc=[{c[0]},{c[1]},{c[2]}]  span={info.span:.3f}\nminY={info.minY:.4f}",
                      fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "final_shapes.png"), dpi=150)
    plt.close(fig)


def save_curvature_plots(results):
    fig, axes = plt.subplots(1, len(results), figsize=(5 * len(results), 4))
    for ax, (name, res) in zip(axes, results.items()):
        c = res["best_c"]
        out = coeffs_to_curve_cheb(c, L, Npts, theta0, np.array([0.0, 0.0]))
        ax.plot(out.s, out.kappa, linewidth=2, color=COLORS[name])
        ax.set_xlabel("s"); ax.set_ylabel(r"$\kappa(s)$")
        ax.set_title(f"{name}: curvature", fontsize=9); ax.grid(True)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "curvatures.png"), dpi=150)
    plt.close(fig)


def save_value_slices(results):
    """Save value-function heatmaps for approaches that have a Q-table."""
    q_approaches = {k: v for k, v in results.items() if v["Q"] is not None}
    if not q_approaches:
        return
    fig, axes = plt.subplots(1, len(q_approaches), figsize=(6 * len(q_approaches), 5))
    if len(q_approaches) == 1:
        axes = [axes]
    for ax, (name, res) in zip(axes, q_approaches.items()):
        Q = res["Q"]
        vals = np.arange(cmin, cmax + 1)
        V = np.zeros((nVals, nVals))
        for i1, c1 in enumerate(vals):
            for i0, c0 in enumerate(vals):
                si = cilia_state_index(np.array([c0, c1, 0]), cmin, cmax)
                V[i1, i0] = np.max(Q[si, :])
        im = ax.imshow(V, origin="lower",
                       extent=[vals[0]-0.5, vals[-1]+0.5, vals[0]-0.5, vals[-1]+0.5],
                       aspect="equal")
        fig.colorbar(im, ax=ax, shrink=0.8)
        ax.set_xlabel("c0"); ax.set_ylabel("c1")
        ax.set_title(f"{name}\nV(c0,c1 | c2=0)", fontsize=9); ax.grid(True)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "value_slices.png"), dpi=150)
    plt.close(fig)


def save_trajectories(results):
    """3-D coefficient trajectories for approaches with Q-tables."""
    q_approaches = {k: v for k, v in results.items() if v["Q"] is not None}
    if not q_approaches:
        return
    fig = plt.figure(figsize=(6 * len(q_approaches), 5))
    for i, (name, res) in enumerate(q_approaches.items()):
        trajC, _ = greedy_rollout(res["Q"])
        ax = fig.add_subplot(1, len(q_approaches), i + 1, projection="3d")
        ax.plot(trajC[0], trajC[1], trajC[2], "-o", linewidth=2, color=COLORS[name])
        ax.set_xlabel("c0"); ax.set_ylabel("c1"); ax.set_zlabel("c2")
        ax.set_title(f"{name}\nGreedy rollout", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "trajectories.png"), dpi=150)
    plt.close(fig)


def save_span_boxplot(results):
    """Box-plot of final-episode spans across the 4 approaches."""
    fig, ax = plt.subplots(figsize=(8, 5))
    data = []
    labels = []
    colors_list = []
    for name, res in results.items():
        # Use last 2000 episodes as evaluation window
        data.append(res["span_history"][-2000:])
        labels.append(name)
        colors_list.append(COLORS[name])
    bp = ax.boxplot(data, labels=labels, patch_artist=True)
    for patch, color in zip(bp["boxes"], colors_list):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)
    ax.set_ylabel("Span")
    ax.set_title("Distribution of Final-Shape Span (last 2000 episodes)")
    ax.grid(True, axis="y")
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "span_boxplot.png"), dpi=150)
    plt.close(fig)


def save_reward_components(results):
    """Bar chart of reward components for each approach's best shape."""
    names = list(results.keys())
    spans = []; ebends = []; pwalls = []; rewards = []
    for name in names:
        c = results[name]["best_c"]
        out = coeffs_to_curve_cheb(c, L, Npts, theta0, np.array([0.0, 0.0]))
        R, info = cilia_reward_forward(out, params)
        spans.append(info.span)
        ebends.append(info.Ebend)
        pwalls.append(info.Pwall)
        rewards.append(R)

    x = np.arange(len(names))
    width = 0.2
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - 1.5*width, spans,   width, label="span",   color="#2ecc71")
    ax.bar(x - 0.5*width, ebends,  width, label="E_bend", color="#e67e22")
    ax.bar(x + 0.5*width, pwalls,  width, label="P_wall", color="#e74c3c")
    ax.bar(x + 1.5*width, rewards, width, label="R_total", color="#3498db")
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=8)
    ax.set_ylabel("Value")
    ax.set_title("Reward Decomposition for Best Shape")
    ax.legend(); ax.grid(True, axis="y")
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "reward_components.png"), dpi=150)
    plt.close(fig)


# ═══════════════════════════════════════════════════════════════════════════
# Main entry point
# ═══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    results = {}

    approaches = [
        ("Random",                run_random_baseline),
        ("Q-learning (ε=0)",      run_qlearning_greedy),
        ("Q-learning + ε-greedy", run_qlearning_epsgreedy),
        ("Greedy local search",   run_greedy_local),
        ("SARSA + ε-greedy",      run_sarsa_epsgreedy),
    ]

    for name, func in approaches:
        print(f"\n{'='*60}")
        print(f"  Running: {name}")
        print(f"{'='*60}")
        t0 = time.time()
        res = func(seed=42)
        elapsed = time.time() - t0
        res["elapsed"] = elapsed
        results[name] = res
        print(f"  Done in {elapsed:.1f}s  |  best span = {res['best_span']:.4f}  |  best c = {res['best_c']}")

    # ── Generate all plots ──
    print("\nGenerating plots …")
    save_learning_curves(results)
    save_final_shapes(results)
    save_curvature_plots(results)
    save_value_slices(results)
    save_trajectories(results)
    save_span_boxplot(results)
    save_reward_components(results)
    print(f"All plots saved to {RESULTS_DIR}/")

    # ── Dump numerical summary ──
    summary = {}
    for name, res in results.items():
        c = res["best_c"]
        out = coeffs_to_curve_cheb(c, L, Npts, theta0, np.array([0.0, 0.0]))
        R, info = cilia_reward_forward(out, params)

        # Greedy rollout for Q-learning approaches
        greedy_span = None
        greedy_c = None
        if res["Q"] is not None:
            trajC, gc = greedy_rollout(res["Q"])
            gout = coeffs_to_curve_cheb(gc, L, Npts, theta0, np.array([0.0, 0.0]))
            _, ginfo = cilia_reward_forward(gout, params)
            greedy_span = float(ginfo.span)
            greedy_c = gc.tolist()

        summary[name] = {
            "best_c": c.tolist(),
            "best_span": float(res["best_span"]),
            "best_reward": float(R),
            "best_Ebend": float(info.Ebend),
            "best_Pwall": float(info.Pwall),
            "best_minY": float(info.minY),
            "greedy_rollout_span": greedy_span,
            "greedy_rollout_c": greedy_c,
            "mean_return_last2k": float(np.mean(res["ep_return"][-2000:])),
            "mean_span_last2k": float(np.mean(res["span_history"][-2000:])),
            "std_span_last2k": float(np.std(res["span_history"][-2000:])),
            "elapsed_s": float(res["elapsed"]),
        }

    with open(os.path.join(RESULTS_DIR, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 60)
    print("  SUMMARY")
    print("=" * 60)
    for name, s in summary.items():
        print(f"\n  {name}")
        print(f"    Best span:          {s['best_span']:.4f}   c = {s['best_c']}")
        print(f"    Best reward:        {s['best_reward']:.4f}")
        print(f"    Ebend / Pwall:      {s['best_Ebend']:.4f} / {s['best_Pwall']:.6f}")
        print(f"    Mean span (last 2k):{s['mean_span_last2k']:.4f} ± {s['std_span_last2k']:.4f}")
        if s["greedy_rollout_span"] is not None:
            print(f"    Greedy rollout:     span={s['greedy_rollout_span']:.4f}, c={s['greedy_rollout_c']}")
        print(f"    Elapsed:            {s['elapsed_s']:.1f}s")
    print()
