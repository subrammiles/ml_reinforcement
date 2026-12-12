"""Multi-armed bandits: the exploration vs. exploitation trade-off.

A slot machine with several arms; each arm pays out with a different, unknown
average. Every pull you must decide:
    EXPLOIT: pull the arm that looks best so far, or
    EXPLORE: try another arm to learn more about it.
Pure exploitation can lock onto a bad arm forever; pure exploration wastes pulls.
Real uses: A/B testing, ad selection, recommendations, clinical trials.
"""
import numpy as np

N_ARMS, STEPS, RUNS = 10, 1_000, 300


def run(choose, seed):
    """Play one bandit problem for STEPS pulls with a given strategy."""
    rng = np.random.default_rng(seed)
    true_means = rng.normal(0, 1, N_ARMS)        # hidden from the agent
    best = np.argmax(true_means)
    estimates = np.zeros(N_ARMS)                 # agent's estimate of each arm's value
    counts = np.zeros(N_ARMS)
    successes, failures = np.ones(N_ARMS), np.ones(N_ARMS)   # for Thompson sampling
    rewards, optimal = np.zeros(STEPS), np.zeros(STEPS)
    for t in range(STEPS):
        arm = choose(t, estimates, counts, successes, failures, rng)
        reward = rng.normal(true_means[arm], 1)
        counts[arm] += 1
        estimates[arm] += (reward - estimates[arm]) / counts[arm]   # running average
        if reward > 0:                                              # treat >0 as a "win"
            successes[arm] += 1
        else:
            failures[arm] += 1
        rewards[t], optimal[t] = reward, arm == best
    regret = true_means[best] * STEPS - rewards.sum()   # vs. always pulling the best arm
    return rewards, optimal, regret


def epsilon_greedy(eps):
    def choose(t, est, cnt, s, f, rng):
        if rng.random() < eps:
            return rng.integers(N_ARMS)                      # explore
        return rng.choice(np.flatnonzero(est == est.max()))  # exploit (break ties randomly)
    return choose


def ucb(c=2.0):
    """Upper Confidence Bound: prefer arms that are good OR rarely tried."""
    def choose(t, est, cnt, s, f, rng):
        if (cnt == 0).any():
            return int(np.argmin(cnt))                       # try every arm once
        return int(np.argmax(est + c * np.sqrt(np.log(t + 1) / cnt)))
    return choose


def thompson():
    """Thompson sampling: sample a plausible win-rate for each arm, pick the highest."""
    def choose(t, est, cnt, s, f, rng):
        return int(np.argmax(rng.beta(s, f)))
    return choose


strategies = {
    "greedy (eps=0)": epsilon_greedy(0.0),
    "eps-greedy 0.01": epsilon_greedy(0.01),
    "eps-greedy 0.1": epsilon_greedy(0.1),
    "UCB (c=2)": ucb(),
    "Thompson sampling": thompson(),
}

print(f"{N_ARMS} arms, {STEPS} pulls, averaged over {RUNS} different bandit problems\n")
print(f"{'strategy':<19} {'avg reward':>10} {'best arm % (last 100)':>22} {'regret':>8}")
for name, choose in strategies.items():
    results = [run(choose, seed) for seed in range(RUNS)]
    avg_reward = np.mean([r.mean() for r, _, _ in results])
    late_optimal = np.mean([o[-100:].mean() for _, o, _ in results])
    regret = np.mean([g for _, _, g in results])
    print(f"{name:<19} {avg_reward:10.3f} {late_optimal:21.0%} {regret:8.0f}")

# What to notice:
#  - pure greedy often gets stuck on the first arm that looked good
#  - a little exploration (eps=0.1) finds the best arm far more often
#  - UCB and Thompson explore cleverly: more where they are uncertain
# Regret = reward lost compared with always pulling the best arm (lower is better).
