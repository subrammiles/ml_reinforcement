"""Markov Decision Processes and dynamic programming: value iteration and policy iteration.

An MDP is described by:
    states S, actions A,
    transition probabilities P(s' | s, a)   (moves can be random),
    rewards R, and a discount factor gamma.
When P and R are KNOWN, we can compute the best policy exactly by planning,
with no trial and error. (Later lessons learn without knowing P and R.)

Grid world (4x4). The agent slips: the intended move happens with
probability 0.8, otherwise it moves to one side (0.1 each).
    S . . .        S = start, G = goal (+1), H = hole (-1)
    . H . H        each step costs -0.04
    . . . H
    H . . G
"""
import numpy as np

GRID = ["S...",
        ".H.H",
        "...H",
        "H..G"]
ROWS, COLS = 4, 4
ACTIONS = {0: (-1, 0), 1: (0, 1), 2: (1, 0), 3: (0, -1)}   # up, right, down, left
ARROWS = {0: "↑", 1: "→", 2: "↓", 3: "←"}
STEP_REWARD, SLIP = -0.04, 0.1


def is_terminal(r, c):
    return GRID[r][c] in "GH"


def move(r, c, a):
    dr, dc = ACTIONS[a]
    nr, nc = r + dr, c + dc
    return (nr, nc) if 0 <= nr < ROWS and 0 <= nc < COLS else (r, c)   # walls: stay put


def transitions(r, c, a):
    """List of (probability, next_state, reward) for taking action a in state (r, c)."""
    out = []
    for prob, actual in [(1 - 2 * SLIP, a), (SLIP, (a + 1) % 4), (SLIP, (a + 3) % 4)]:
        nr, nc = move(r, c, actual)
        cell = GRID[nr][nc]
        reward = 1.0 if cell == "G" else -1.0 if cell == "H" else STEP_REWARD
        out.append((prob, (nr, nc), reward))
    return out


def q_value(V, r, c, a, gamma):
    """Expected return of taking action a in (r, c), then following values V."""
    return sum(p * (rew + gamma * (0 if is_terminal(*s2) else V[s2])) for p, s2, rew in transitions(r, c, a))


def value_iteration(gamma=0.95, tol=1e-6):
    """Repeat the Bellman optimality update until values stop changing:
       V(s) = max_a  sum_s'  P(s'|s,a) * [R + gamma * V(s')]"""
    V = np.zeros((ROWS, COLS))
    for sweep in range(1, 1_000):
        delta = 0.0
        for r in range(ROWS):
            for c in range(COLS):
                if is_terminal(r, c):
                    continue
                best = max(q_value(V, r, c, a, gamma) for a in ACTIONS)
                delta = max(delta, abs(best - V[r, c]))
                V[r, c] = best
        if delta < tol:
            return V, sweep


def greedy_policy(V, gamma):
    policy = np.zeros((ROWS, COLS), dtype=int)
    for r in range(ROWS):
        for c in range(COLS):
            if not is_terminal(r, c):
                policy[r, c] = max(ACTIONS, key=lambda a: q_value(V, r, c, a, gamma))
    return policy


def policy_iteration(gamma=0.95):
    """Alternate: (1) evaluate the current policy, (2) improve it greedily. Stop when stable."""
    policy = np.zeros((ROWS, COLS), dtype=int)       # start: always go up
    for iteration in range(1, 100):
        V = np.zeros((ROWS, COLS))
        for _ in range(500):                         # policy evaluation (iterative)
            for r in range(ROWS):
                for c in range(COLS):
                    if not is_terminal(r, c):
                        V[r, c] = q_value(V, r, c, policy[r, c], gamma)
        new_policy = greedy_policy(V, gamma)         # policy improvement
        if (new_policy == policy).all():
            return policy, V, iteration
        policy = new_policy


def show(V, policy):
    for r in range(ROWS):
        cells = []
        for c in range(COLS):
            if GRID[r][c] in "GH":
                cells.append(f"   {GRID[r][c]}   ")
            else:
                cells.append(f"{ARROWS[policy[r, c]]}{V[r, c]:+.2f}")
        print("  " + " | ".join(cells))


gamma = 0.95
V, sweeps = value_iteration(gamma)
policy = greedy_policy(V, gamma)
print(f"Value iteration converged after {sweeps} sweeps. Value of each state and best action:")
show(V, policy)
print("Notice: next to holes the best action often points AWAY from the hole,")
print("because a slip could drop the agent in.")

pi_policy, pi_V, iterations = policy_iteration(gamma)
print(f"\nPolicy iteration converged after {iterations} improvement steps.")
print("Same policy as value iteration:", bool((pi_policy == policy).all()))

# Effect of the discount factor on the start state's value
print("\nValue of the start state for different gamma:")
for g in [0.5, 0.9, 0.99]:
    v, _ = value_iteration(g)
    print(f"  gamma={g}: V(start) = {v[0, 0]:+.3f}")
# Small gamma: the distant +1 goal is worth little now. Large gamma: far-sighted.
