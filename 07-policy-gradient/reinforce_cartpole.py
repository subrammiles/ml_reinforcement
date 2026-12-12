"""Policy gradients with REINFORCE, on CartPole.

Value-based methods (Q-learning, DQN) learn action VALUES, then act greedily.
Policy-gradient methods learn the POLICY directly: a network outputs the
probability of each action, and training makes actions that led to high
returns more likely and the others less likely:

    loss = - sum_t  log pi(a_t | s_t) * G_t

Advantages: works with continuous actions and with stochastic policies.
This is the family behind PPO, which is used to fine-tune language models (RLHF).
Needs: pip install gymnasium torch
"""
import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn

SEED = 0
torch.manual_seed(SEED)
env = gym.make("CartPole-v1")

policy = nn.Sequential(nn.Linear(4, 128), nn.ReLU(), nn.Linear(128, 2))   # logits for 2 actions
optimizer = torch.optim.Adam(policy.parameters(), lr=1e-2)
GAMMA, EPISODES = 0.99, 600


def discounted_returns(rewards):
    """G_t for every step, computed backwards."""
    G, out = 0.0, []
    for r in reversed(rewards):
        G = r + GAMMA * G
        out.append(G)
    return list(reversed(out))


recent = []
best_avg, best_weights, best_episode = -1.0, None, 0
for episode in range(1, EPISODES + 1):
    state, _ = env.reset(seed=SEED + episode)
    log_probs, rewards = [], []
    done = False
    while not done:
        logits = policy(torch.as_tensor(state, dtype=torch.float32))
        dist = torch.distributions.Categorical(logits=logits)
        action = dist.sample()                      # sample: the policy explores by itself
        log_probs.append(dist.log_prob(action))
        state, reward, terminated, truncated, _ = env.step(action.item())
        rewards.append(reward)
        done = terminated or truncated

    returns = torch.tensor(discounted_returns(rewards))
    # Baseline: subtract the mean (and scale). "Better than usual" actions get
    # pushed up, "worse than usual" pushed down. This greatly reduces noise.
    returns = (returns - returns.mean()) / (returns.std() + 1e-8)
    loss = -(torch.stack(log_probs) * returns).sum()

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    recent.append(sum(rewards))
    # Keep the best policy so far: REINFORCE's progress goes up AND down.
    if len(recent) >= 50 and np.mean(recent[-50:]) > best_avg:
        best_avg, best_episode = np.mean(recent[-50:]), episode
        best_weights = {k: v.clone() for k, v in policy.state_dict().items()}
    if episode % 50 == 0:
        print(f"episode {episode:3d} | average reward (last 50) {np.mean(recent[-50:]):6.1f}")

# Test the best policy: take the most likely action instead of sampling
print(f"\nBest 50-episode average during training: {best_avg:.0f} (episode {best_episode})")
policy.load_state_dict(best_weights)
scores = []
for i in range(10):
    state, _ = env.reset(seed=1_000 + i)
    total, done = 0, False
    while not done:
        with torch.no_grad():
            action = int(policy(torch.as_tensor(state, dtype=torch.float32)).argmax())
        state, reward, terminated, truncated, _ = env.step(action)
        total += reward
        done = terminated or truncated
    scores.append(total)
print(f"Greedy policy over 10 test episodes: average {np.mean(scores):.0f} steps (max 500)")

with torch.no_grad():
    probs = torch.softmax(policy(torch.tensor([0.0, 0.0, 0.1, 0.0])), dim=0)
print(f"Pole leaning right (angle +0.1): P(push left)={probs[0]:.2f}, P(push right)={probs[1]:.2f}")
env.close()

# REINFORCE is simple but noisy, because it needs whole episodes and full returns.
# Actor-critic methods (A2C, PPO) add a learned value function as the baseline.
