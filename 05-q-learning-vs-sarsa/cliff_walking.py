"""Tabular Q-learning vs. SARSA on the Cliff Walking problem.

Both learn Q(s, a) from experience with an epsilon-greedy policy:
    SARSA (on-policy):      target = r + gamma * Q(s', a')       a' = the action actually taken next
    Q-learning (off-policy): target = r + gamma * max_a Q(s', a)  the BEST next action

Grid 4 x 12. Start bottom-left, goal bottom-right. The bottom row between them
is a cliff: stepping in gives -100 and sends you back to start. Every step -1.

    . . . . . . . . . . . .
    . . . . . . . . . . . .
    . . . . . . . . . . . .
    S C C C C C C C C C C G
"""
import numpy as np

ROWS, COLS = 4, 12
START, GOAL = (3, 0), (3, 11)
MOVES = [(-1, 0), (0, 1), (1, 0), (0, -1)]   # up, right, down, left
ARROWS = "↑→↓←"


def step(state, action):
    r, c = state
    dr, dc = MOVES[action]
    r, c = min(max(r + dr, 0), ROWS - 1), min(max(c + dc, 0), COLS - 1)
    if r == 3 and 0 < c < 11:          # fell off the cliff
        return START, -100.0, False
    return (r, c), -1.0, (r, c) == GOAL


def choose(Q, state, eps, rng):
    if rng.random() < eps:
        return int(rng.integers(4))
    q = Q[state]
    return int(rng.choice(np.flatnonzero(q == q.max())))


def train(method, episodes=500, alpha=0.5, gamma=1.0, eps=0.1, seed=0):
    rng = np.random.default_rng(seed)
    Q = np.zeros((ROWS, COLS, 4))
    episode_rewards = []
    for _ in range(episodes):
        state, total = START, 0.0
        action = choose(Q, state, eps, rng)
        for _ in range(1_000):
            next_state, reward, done = step(state, action)
            next_action = choose(Q, next_state, eps, rng)
            if method == "sarsa":
                target = reward + gamma * Q[next_state][next_action] * (not done)
            else:  # q-learning
                target = reward + gamma * Q[next_state].max() * (not done)
            Q[state][action] += alpha * (target - Q[state][action])
            state, action, total = next_state, next_action, total + reward
            if done:
                break
        episode_rewards.append(total)
    return Q, np.array(episode_rewards)


def greedy_path(Q):
    """Follow the learned greedy policy (no exploration) and draw it."""
    grid = [["." for _ in range(COLS)] for _ in range(ROWS)]
    for c in range(1, 11):
        grid[3][c] = "C"
    state, steps = START, 0
    while state != GOAL and steps < 50:
        a = int(np.argmax(Q[state]))
        grid[state[0]][state[1]] = ARROWS[a]
        state, _, _ = step(state, a)
        steps += 1
    grid[3][0], grid[3][11] = grid[3][0] if grid[3][0] != "." else "S", "G"
    return "\n".join("  " + " ".join(row) for row in grid), steps


for method in ["sarsa", "q-learning"]:
    runs = [train(method, seed=s) for s in range(20)]
    Q = runs[0][0]
    rewards = np.mean([r for _, r in runs], axis=0)
    path, steps = greedy_path(Q)
    print(f"=== {method.upper()} ===")
    print(f"Average reward per episode while training (last 100 episodes, 20 runs): {rewards[-100:].mean():.1f}")
    print(f"Learned greedy path ({steps} steps):\n{path}\n")

# What to notice:
#  - Q-learning learns the SHORTEST path, right along the cliff edge (optimal).
#  - SARSA learns a SAFER path further from the edge.
#  - Yet during training SARSA earns MORE reward: it knows it still explores
#    10% of the time, and near the cliff a random step is disastrous.
#    Q-learning learns about the best policy while behaving with another one.
