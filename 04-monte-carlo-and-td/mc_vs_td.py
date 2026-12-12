"""Learning values from experience: Monte Carlo vs. Temporal-Difference (TD) learning.

No model this time: the agent only sees episodes it experiences.
    Monte Carlo (MC): wait until the episode ends, then move V(s) toward the
                      actual return G that followed s.
    TD(0):            after EVERY step, move V(s) toward  r + gamma * V(s'),
                      an estimate built from the next state's value ("bootstrapping").

Environment: the classic random walk. States A-E between two exits.
Start at C; each step goes left or right with equal probability.
Exiting right gives +1, exiting left gives 0.

    [exit 0]  A  B  C  D  E  [exit +1]
True values (probability of ending on the right): A=1/6, B=2/6, C=3/6, D=4/6, E=5/6
"""
import numpy as np

STATES = ["A", "B", "C", "D", "E"]
TRUE_V = np.array([1, 2, 3, 4, 5]) / 6


def episode(rng):
    """Return the list of (state, reward, next_state) steps; next_state None = finished."""
    s, steps = 2, []
    while True:
        s2 = s + (1 if rng.random() < 0.5 else -1)
        if s2 == 5:
            steps.append((s, 1.0, None))
            return steps
        if s2 == -1:
            steps.append((s, 0.0, None))
            return steps
        steps.append((s, 0.0, s2))
        s = s2


def monte_carlo(n_episodes, alpha, rng):
    V, errors = np.full(5, 0.5), []
    for _ in range(n_episodes):
        steps = episode(rng)
        G = 0.0
        for s, r, _ in reversed(steps):        # walk backwards to compute returns
            G = r + G                          # gamma = 1 here
            V[s] += alpha * (G - V[s])         # move toward the actual return
        errors.append(np.sqrt(np.mean((V - TRUE_V) ** 2)))
    return V, errors


def td0(n_episodes, alpha, rng):
    V, errors = np.full(5, 0.5), []
    for _ in range(n_episodes):
        for s, r, s2 in episode(rng):
            target = r + (V[s2] if s2 is not None else 0.0)   # TD target
            V[s] += alpha * (target - V[s])                   # update immediately
        errors.append(np.sqrt(np.mean((V - TRUE_V) ** 2)))
    return V, errors


rng = np.random.default_rng(0)
print("One sample episode:", " -> ".join(STATES[s] for s, _, _ in episode(rng)), "-> exit")

V_mc, _ = monte_carlo(1_000, 0.01, np.random.default_rng(1))
V_td, _ = td0(1_000, 0.05, np.random.default_rng(1))
print(f"\n{'state':<6} {'true':>6} {'MC':>6} {'TD(0)':>6}")
for i, name in enumerate(STATES):
    print(f"{name:<6} {TRUE_V[i]:6.3f} {V_mc[i]:6.3f} {V_td[i]:6.3f}")

# Learning speed: average error over 100 repeated experiments
print("\nRoot-mean-squared error of the value estimates (average of 100 runs):")
print(f"{'episodes':>8} {'MC a=0.02':>10} {'TD a=0.05':>10}")
mc_curves = np.mean([monte_carlo(100, 0.02, np.random.default_rng(i))[1] for i in range(100)], axis=0)
td_curves = np.mean([td0(100, 0.05, np.random.default_rng(i))[1] for i in range(100)], axis=0)
for n in [1, 10, 25, 50, 100]:
    print(f"{n:8d} {mc_curves[n - 1]:10.3f} {td_curves[n - 1]:10.3f}")

# Takeaways:
#  - both learn the right values from experience alone, without a model
#  - TD updates during the episode and usually learns faster here
#  - MC needs complete episodes; TD also works for tasks that never end
#  - TD's idea (learn from your own next estimate) is the core of Q-learning
