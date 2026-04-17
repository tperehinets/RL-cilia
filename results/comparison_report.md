# Cilia Task A — Comparison of Five Approaches

## 1. Problem Formulation

### 1.1 Shape Parameterisation

We represent a 2-D inextensible cilium centreline by its **curvature** $\kappa(s)$, where $s \in [0, L]$ is arc length ($L = 1$). The curvature is expanded in a **Chebyshev basis** with a free-tip prefactor:

$$
\kappa(s) = (1 - \xi)\,\sum_{n=0}^{N-1} c_n\,T_n(\xi), \qquad \xi = \frac{2s}{L} - 1 \in [-1,\,1]
$$

where $T_n$ are Chebyshev polynomials of the first kind and $N = 3$ coefficients $\mathbf{c} = (c_0, c_1, c_2)$, each an integer in $[-4, 4]$. The factor $(1 - \xi)$ enforces the free-tip moment condition $\kappa(L) = 0$.

Given $\kappa(s)$, the centreline is reconstructed by integration:

$$
\theta(s) = \theta_0 + \int_0^s \kappa(\sigma)\,d\sigma, \qquad
x(s) = \int_0^s \cos\theta(\sigma)\,d\sigma, \qquad
y(s) = \int_0^s \sin\theta(\sigma)\,d\sigma
$$

with clamped base angle $\theta_0 = \pi/2$ and base position $(x_0, y_0) = (0, 0)$.

### 1.2 State and Action Spaces

| Quantity | Definition |
|---|---|
| **State** | Integer coefficient triple $\mathbf{c} = (c_0, c_1, c_2)$, each $\in [-4, 4]$ |
| **State space** | $|\mathcal{S}| = 9^3 = 729$ discrete states |
| **Action** | Increment or decrement one coefficient by 1 (6 actions total) |
| **Action space** | $|\mathcal{A}| = 6$: $c_0{+}, c_0{-}, c_1{+}, c_1{-}, c_2{+}, c_2{-}$ |
| **Episode horizon** | $H = 25$ steps, starting from $\mathbf{c} = (0, 0, 0)$ |

### 1.3 Reward Structure

The reward is **terminal-only**: during the episode, each non-terminal step incurs a small cost $-0.01$. At the final step ($t = H$), the agent receives:

$$
R = w_x \cdot \text{span} \;-\; w_b \cdot E_{\text{bend}} \;-\; w_w \cdot P_{\text{wall}}
$$

where

| Component | Formula | Weight |
|---|---|---|
| **Span** (objective) | $\text{span} = \max_s x(s) - \min_s x(s)$ | $w_x = 1.0$ |
| **Bending energy** (regulariser) | $E_{\text{bend}} = \int_0^L \kappa(s)^2\,ds$ | $w_b = 0.05$ |
| **Wall penalty** (constraint) | $P_{\text{wall}} = \mu_w \int_0^L [\max(0, -y(s))]^2\,ds$ | $w_w = 1.0,\;\mu_w = 800$ |

The total **episode return** is:

$$
G = \sum_{t=0}^{H-2}(-0.01) + R = R - 0.24
$$

### 1.4 Temporal Difference Learning Framework

All learning approaches in this comparison share the **temporal difference (TD)** framework. The core idea is to update value estimates using the bootstrapped TD error:

$$
\delta_t = \underbrace{r_t + \gamma\,V(s_{t+1})}_{\text{TD target}} - V(s_t)
$$

The approaches differ in how $V(s_{t+1})$ is estimated:

| Method | TD Target | On/Off-policy |
|---|---|---|
| **Q-learning** | $r_t + \gamma \max_{a'} Q(s_{t+1}, a')$ | Off-policy |
| **SARSA** | $r_t + \gamma\, Q(s_{t+1}, a_{t+1})$ | On-policy |

**Off-policy** (Q-learning): The target uses the greedy action $\max_a Q$, regardless of which action the agent actually takes. This means the agent can learn the optimal policy even while following an exploratory policy.

**On-policy** (SARSA): The target uses the action $a_{t+1}$ that the agent actually selects under its current (ε-greedy) policy. This makes SARSA more **conservative** — it learns the value of the policy it actually follows, including the cost of exploration.

---

## 2. Approaches

### 2.1 Random Baseline (ε-greedy, No Learning)

At each step, the agent selects a **uniformly random action** from $\{0, \ldots, 5\}$. No Q-table is maintained and no learning occurs.

$$
a_t \sim \text{Uniform}(\mathcal{A})
$$

**Purpose:** Establishes a lower bound on performance that any learning algorithm should exceed.

### 2.2 Pure Q-learning (ε = 0, No Exploration)

Standard **one-step Q-learning** (off-policy TD control) with an always-greedy policy:

$$
a_t = \arg\max_a Q(s_t, a)
$$

The Q-table is updated via the off-policy TD rule:

$$
Q(s_t, a_t) \leftarrow Q(s_t, a_t) + \alpha\,\Big[r_t + \gamma \max_{a'} Q(s_{t+1}, a') - Q(s_t, a_t)\Big]
$$

with $\gamma = 1.0$ and decaying learning rate $\alpha_{\text{ep}} = \max\!\big(0.05,\; 0.40 \times 0.995^{\text{ep}}\big)$.

Since $Q$ is initialised to zero and $\epsilon = 0$, the agent always takes action 0 initially, creating a **severe exploration bottleneck**.

**Purpose:** Demonstrates Q-learning failure without exploration.

### 2.3 Q-learning + ε-greedy (Standard Off-policy TD)

Q-learning with **decaying ε-greedy** exploration:

$$
a_t = \begin{cases}
\text{random action} & \text{with probability } \epsilon \\
\arg\max_a Q(s_t, a) & \text{otherwise}
\end{cases}
$$

The Q-update uses the **off-policy** target (bootstraps from $\max_a Q$):

$$
Q(s_t, a_t) \leftarrow Q(s_t, a_t) + \alpha\,\Big[r_t + \gamma \max_{a'} Q(s_{t+1}, a') - Q(s_t, a_t)\Big]
$$

Both $\alpha$ and $\epsilon$ decay exponentially:

$$
\alpha_{\text{ep}} = \max(0.05,\; 0.40 \times 0.995^{\text{ep}}), \qquad
\epsilon_{\text{ep}} = \max(0.01,\; 0.50 \times 0.999^{\text{ep}})
$$

**Purpose:** The "gold standard" tabular RL approach, combining off-policy learning with ε-greedy exploration.

### 2.4 Greedy Local Search (Myopic, No RL)

At each step, the agent evaluates **all 6 neighbouring shapes** by computing their full reward $R(\mathbf{c}')$ and picks the best one:

$$
a_t = \begin{cases}
\text{random action} & \text{with probability } \epsilon \\
\arg\max_a R\!\big(\text{shape after action } a\big) & \text{otherwise}
\end{cases}
$$

No Q-table is learned. This is a **myopic hill-climbing** strategy.

**Purpose:** Shows what a purely greedy, non-learning approach can achieve.

### 2.5 SARSA + ε-greedy (On-policy TD Learning)

**SARSA** (State–Action–Reward–State–Action) is an on-policy TD control algorithm. Like Q-learning, it maintains a Q-table, but the TD update uses the **actual next action** $a_{t+1}$ chosen by the ε-greedy policy, not the greedy maximum:

$$
Q(s_t, a_t) \leftarrow Q(s_t, a_t) + \alpha\,\Big[r_t + \gamma\, Q(s_{t+1}, a_{t+1}) - Q(s_t, a_t)\Big]
$$

where $a_{t+1}$ is selected by the same ε-greedy policy.

**Key difference from Q-learning:** Since SARSA bootstraps from the exploratory action $a_{t+1}$ rather than $\max_a Q$, it learns the value of the **policy it actually follows** (including random exploration moves). This makes SARSA:

- **More conservative** — it accounts for the "cost" of future exploration.
- **Safer in penalty-heavy environments** — it avoids paths that look good under a greedy policy but are risky under the actual ε-greedy behaviour.
- **Slower to converge** — Q-values are pulled down by the exploratory actions, requiring more episodes to learn.

**Mathematical comparison:**

At any non-terminal state $s_{t+1}$, the expected SARSA target is:

$$
\mathbb{E}[Q(s_{t+1}, a_{t+1})] = (1 - \epsilon)\,\max_{a'} Q(s_{t+1}, a') + \frac{\epsilon}{|\mathcal{A}|}\sum_{a'} Q(s_{t+1}, a')
$$

whereas Q-learning always uses $\max_{a'} Q(s_{t+1}, a')$. Since $\max \geq \text{mean}$, we have:

$$
\text{Q-learning target} \geq \text{SARSA target (in expectation)}
$$

This means Q-learning is **optimistic** about future value, while SARSA is more realistic given the current exploratory policy.

**Purpose:** Provides a direct comparison of on-policy vs. off-policy TD learning on the same problem.

---

## 3. Results

### 3.1 Summary Table

| Approach | Best Span | Best $R$ | $E_{\text{bend}}$ | Mean Span (last 2k) | Greedy Span | Time |
|---|---|---|---|---|---|---|
| **Random** | **0.946** | 0.209 | 14.744 | 0.531 ± 0.209 | — | 23.7s |
| **Q-learn (ε=0)** | 0.878 | **0.571** | 6.133 | 0.500 ± 0.000 | 0.500 | 24.5s |
| **Q-learn + ε-greedy** | **0.946** | 0.209 | 14.744 | **0.850 ± 0.051** | **0.854** | 23.5s |
| **Greedy local** | 0.923 | 0.462 | 9.220 | 0.785 ± 0.014 | — | 141.9s |
| **SARSA + ε-greedy** | **0.946** | 0.209 | 14.744 | 0.685 ± 0.124 | 0.813 | 23.8s |

### 3.2 Learning Curves

![Learning curves showing episode return and span over training for all five approaches](learning_curves.png)

**Key observations:**

- **Random** (grey): Returns fluctuate wildly with no upward trend — no learning occurs.
- **Q-learning ε=0** (red): Converges quickly but to a **suboptimal** fixed policy (span ≈ 0.500). Without exploration, it locks into the first reasonable trajectory it finds.
- **Q-learning + ε-greedy** (green): Clear learning signal — returns increase steadily → converges to span ≈ 0.850. The best overall performance.
- **Greedy local search** (blue): Converges well (span ≈ 0.785) with very low variance, but plateaus below Q-learning + ε-greedy.
- **SARSA + ε-greedy** (purple): Learns but converges slower and to a lower level (span ≈ 0.685) than Q-learning + ε-greedy. The on-policy nature makes it more conservative — it accounts for the cost of exploratory moves in its value estimates.

### 3.3 Final Best Shapes

![Best shapes found by each approach](final_shapes.png)

### 3.4 Curvature Profiles

![Curvature profiles of best shapes](curvatures.png)

### 3.5 Value Function Heatmaps

![Value function slices at c2=0 for Q-learning approaches and SARSA](value_slices.png)

Three approaches have Q-tables to visualise:

- **Q-learning (ε=0)**: Very sparse — most states never visited.
- **Q-learning + ε-greedy**: Rich, well-explored landscape with a clear high-value ridge.
- **SARSA + ε-greedy**: Also well-explored, but **V-values are systematically lower** than Q-learning + ε-greedy. This is exactly the theoretical prediction — SARSA learns the value of the ε-greedy policy (which includes random exploration moves), not the optimal policy.

### 3.6 Greedy Rollout Trajectories

![3D trajectories in coefficient space](trajectories.png)

| Approach | Greedy Rollout Final $\mathbf{c}$ | Greedy Span |
|---|---|---|
| Q-learning (ε=0) | $[0, 2, -1]$ | 0.500 |
| Q-learning + ε-greedy | $[2, 0, 1]$ | **0.854** |
| SARSA + ε-greedy | $[0, 3, 2]$ | 0.813 |

### 3.7 Span Distribution

![Boxplot of span distributions in last 2000 episodes](span_boxplot.png)

| Approach | Median | IQR | Interpretation |
|---|---|---|---|
| Random | ~0.53 | Wide | Unreliable, high variance |
| Q-learning (ε=0) | 0.500 | 0 | Stuck in local optimum |
| Q-learning + ε-greedy | ~0.854 | Narrow | **Best: high & consistent** |
| Greedy local | ~0.785 | Very narrow | Good but plateaued |
| SARSA + ε-greedy | ~0.685 | Moderate | Conservative, still exploring |

### 3.8 Reward Decomposition

![Reward component breakdown](reward_components.png)

---

## 4. Analysis & Discussion

### 4.1 The Exploration–Exploitation Trade-off

| | Q-learning (ε=0) | Q-learning + ε-greedy | Improvement |
|---|---|---|---|
| Mean span (last 2k) | 0.500 | **0.850** | **+70%** |
| States explored | Very few | Most of 729 | — |
| Policy diversity | 1 trajectory | Multiple high-quality | — |

Without exploration, Q-learning is trapped in a **local optimum**. This is the classic exploration-exploitation dilemma.

### 4.2 Q-learning vs. SARSA: Off-policy vs. On-policy TD

This is the most theoretically interesting comparison:

| | Q-learning + ε-greedy | SARSA + ε-greedy |
|---|---|---|
| **TD target** | $r + \gamma \max_a Q(s', a)$ | $r + \gamma\, Q(s', a')$ |
| **Policy learned** | Optimal (greedy) | Behaviour (ε-greedy) |
| Mean span (last 2k) | **0.850 ± 0.051** | 0.685 ± 0.124 |
| Greedy rollout span | **0.854** | 0.813 |
| Variance | Low (converged) | Higher (still adjusting) |

**Why does Q-learning outperform SARSA here?**

1. **Optimistic bootstrap:** Q-learning's $\max_a Q$ target is inherently optimistic — it assumes the agent will act greedily in the future, even though it currently explores. This optimism drives the agent to quickly discover and commit to high-value trajectories.

2. **SARSA's conservatism:** SARSA accounts for the fact that with probability ε, the agent will take a random (potentially bad) action. This pulls Q-values down, especially in states where random actions lead to poor shapes. In our environment, random actions near the boundary (c near ±4) can cause coefficient clipping, wasting steps — SARSA "sees" this cost but Q-learning ignores it.

3. **Higher variance:** SARSA's on-policy nature means its Q-values fluctuate more as ε decays, since the policy itself is changing. Q-learning's off-policy target is more stable.

4. **Greedy rollout gap:** Interestingly, SARSA's greedy rollout span (0.813) is closer to Q-learning's (0.854) than the training average suggests (0.685 vs. 0.850). This indicates SARSA has learned a reasonable policy but its training-time behaviour is degraded by ongoing exploration.

**When would SARSA be preferred?**
In environments with **catastrophic penalties** (e.g., if the wall crash penalty were active and very large), SARSA's conservatism would be an advantage — it would learn to avoid risky states that are only safe under a perfectly greedy policy but dangerous when occasional random moves occur. In our terminal-reward setting with mild penalties, Q-learning's optimism is more beneficial.

### 4.3 Myopic vs. Far-sighted Planning

**Greedy local search** (span ≈ 0.785) vs. **Q-learning + ε-greedy** (span ≈ 0.850):

The myopic approach cannot "plan ahead" — it always takes the immediately best action. It gets stuck in local optima where every single-step change is worse, even though a multi-step sequence would improve the shape. Q-learning can learn to take temporarily suboptimal actions to reach a better final shape.

Greedy search is also **6× slower** (142s vs. 24s) since it evaluates all 6 neighbours at every step.

### 4.4 Span vs. Reward Trade-off

The highest-span shapes ($\mathbf{c} = [\pm 3, 0, \pm 4]$, span = 0.946) have very high bending energy ($E_{\text{bend}} = 14.7$), giving total reward of only 0.209. The reward function creates a **Pareto trade-off**, and the learning agents discover balanced shapes.

### 4.5 Convergence Analysis

| Approach | Episodes to plateau | Final stability |
|---|---|---|
| Random | Never | None |
| Q-learning (ε=0) | ~100 | Completely static |
| Q-learning + ε-greedy | ~3,000 | Very stable (σ = 0.051) |
| Greedy local search | ~2,000 | Most stable (σ = 0.014) |
| SARSA + ε-greedy | ~5,000+ | Still fluctuating (σ = 0.124) |

SARSA converges slowest because (a) on-policy updates are noisier and (b) the shifting ε modifies the policy being evaluated during training.

---

## 5. Conclusions

1. **Q-learning + ε-greedy is the best overall approach** — highest consistent span (0.850), well-structured value function, efficient (~24s).

2. **Exploration is critical.** Without ε-greedy, Q-learning achieves only 59% of the optimal span (0.500 vs. 0.850) — a 70% improvement is left on the table.

3. **Q-learning outperforms SARSA** on this task (span 0.850 vs. 0.685) because of its optimistic off-policy bootstrap. SARSA's conservatism is unnecessarily cautious in this terminal-reward setting.

4. **SARSA's greedy policy is better than its training performance suggests** (0.813 vs. 0.685). The gap exists because SARSA learns values for the ε-greedy behaviour policy, not the greedy evaluation policy.

5. **Greedy local search is competitive but limited** (span 0.785) — it cannot plan multi-step strategies and is 6× slower.

6. **Random search is unreliable** — high variance, poor average performance despite occasionally finding extreme shapes.

7. **The bending penalty shapes all learned policies.** All methods trade span for lower bending energy, as dictated by the reward function.

---

## 6. Hyperparameters

| Parameter | Value | Description |
|---|---|---|
| $L$ | 1.0 | Arc length |
| $N_{\text{pts}}$ | 400 | Discretisation points |
| $\theta_0$ | $\pi/2$ | Clamped base angle |
| $c_{\min}, c_{\max}$ | $-4, 4$ | Coefficient bounds |
| $H$ | 25 | Episode horizon |
| $N_{\text{episodes}}$ | 10,000 | Training episodes |
| $\alpha_0 / \alpha_{\min}$ | 0.40 / 0.05 | Learning rate |
| $\alpha_{\text{decay}}$ | 0.995 | Learning rate decay |
| $\gamma$ | 1.0 | Discount factor |
| $\epsilon_0 / \epsilon_{\min}$ | 0.50 / 0.01 | Exploration rate |
| $\epsilon_{\text{decay}}$ | 0.999 | Exploration decay |
| $w_x, w_b, w_w$ | 1.0, 0.05, 1.0 | Reward weights |
| $\mu_{\text{wall}}$ | 800 | Wall penalty strength |

---

*Report generated by `compare_approaches.py`. All experiments: seed = 42.*
