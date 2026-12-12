"""Reinforcement learning basics: agent, environment, state, action, reward, return.

The agent-environment loop:
    1. the agent sees the current STATE
    2. it picks an ACTION
    3. the environment returns a REWARD and the next state
    4. repeat until the episode ends
The goal is to maximise the total (discounted) reward, called the RETURN.

Environment: a corridor of 7 cells. Start in the middle (cell 3).
Cell 6 is treasure (+1, episode ends). Cell 0 is a pit (-1, episode ends).
Every step costs -0.01, so shorter paths are better.

    [pit] [ 1 ] [ 2 ] [start] [ 4 ] [ 5 ] [treasure]
      0     1     2      3      4     5       6
"""
import random

LEFT, RIGHT = 0, 1
ACTION_NAMES = {LEFT: "left", RIGHT: "right"}


class Corridor:
    """A tiny environment with the same interface style as Gymnasium: reset() and step()."""

    def __init__(self, length=7, start=3):
        self.length, self.start = length, start
        self.state = start

    def reset(self):
        self.state = self.start
        return self.state

    def step(self, action):
        self.state += 1 if action == RIGHT else -1
        if self.state == self.length - 1:
            return self.state, 1.0, True       # next state, reward, episode finished?
        if self.state == 0:
            return self.state, -1.0, True
        return self.state, -0.01, False


def run_episode(env, policy, show=False, max_steps=100):
    state = env.reset()
    rewards = []
    for t in range(max_steps):
        action = policy(state)
        next_state, reward, done = env.step(action)
        if show:
            print(f"  t={t}: state {state} -> {ACTION_NAMES[action]:<5} -> state {next_state}, reward {reward:+.2f}")
        rewards.append(reward)
        state = next_state
        if done:
            break
    return rewards


def discounted_return(rewards, gamma):
    """G = r1 + gamma*r2 + gamma^2*r3 + ...  (gamma < 1 makes later rewards count less)"""
    return sum(r * gamma ** t for t, r in enumerate(rewards))


random.seed(0)
env = Corridor()


def random_policy(state):
    return random.choice([LEFT, RIGHT])


def always_right(state):
    return RIGHT


print("One episode with a RANDOM policy:")
rewards = run_episode(env, random_policy, show=True)
print(f"  total reward {sum(rewards):+.2f}, steps {len(rewards)}")

print("\nOne episode with the ALWAYS-RIGHT policy:")
rewards = run_episode(env, always_right, show=True)
print(f"  total reward {sum(rewards):+.2f}, steps {len(rewards)}")

# A policy is judged by its AVERAGE return over many episodes (environments can be random)
for name, policy in [("random", random_policy), ("always right", always_right)]:
    returns = [sum(run_episode(env, policy)) for _ in range(10_000)]
    wins = sum(r > 0 for r in returns) / len(returns)
    print(f"\n{name:<13} average return {sum(returns) / len(returns):+.3f}, reaches treasure {wins:.0%} of the time")

# Discounting: how much future rewards are worth today
rewards = run_episode(env, always_right)
print("\nRewards of the always-right episode:", rewards)
for gamma in [1.0, 0.9, 0.5]:
    print(f"  discounted return with gamma={gamma}: {discounted_return(rewards, gamma):+.3f}")
# gamma close to 1 = far-sighted agent; small gamma = short-sighted agent.

# The point of RL: we gave NO examples of correct actions, only rewards.
# The agent has to discover a good policy by trying things (later lessons).
