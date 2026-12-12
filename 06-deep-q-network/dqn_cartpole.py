"""Deep Q-Network (DQN): Q-learning with a neural network, on CartPole.

CartPole: balance a pole on a moving cart. State = 4 numbers (cart position and
velocity, pole angle and angular velocity). Actions: push left or right.
Reward +1 for every step the pole stays up; an episode ends when it falls
or after 500 steps.

Too many states for a Q-table, so a network estimates Q(s, ·). Two tricks make
it stable:
  1. Experience replay: store transitions and train on random mini-batches,
     which breaks the correlation between consecutive steps.
  2. Target network: a slowly updated copy computes the targets, so the
     targets do not shift every time the main network learns.
Needs: pip install gymnasium torch
"""
import random
from collections import deque

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn

SEED = 0
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

env = gym.make("CartPole-v1")
n_states, n_actions = env.observation_space.shape[0], env.action_space.n


def make_net():
    return nn.Sequential(nn.Linear(n_states, 64), nn.ReLU(),
                         nn.Linear(64, 64), nn.ReLU(),
                         nn.Linear(64, n_actions))


q_net, target_net = make_net(), make_net()
target_net.load_state_dict(q_net.state_dict())
optimizer = torch.optim.Adam(q_net.parameters(), lr=1e-3)
replay = deque(maxlen=50_000)

GAMMA, BATCH, EPISODES = 0.99, 64, 300
eps, EPS_MIN, EPS_DECAY = 1.0, 0.02, 0.98     # explore a lot at first, then less
TARGET_SYNC = 500                              # copy weights to the target net every N steps


def act(state):
    if random.random() < eps:
        return env.action_space.sample()
    with torch.no_grad():
        return int(q_net(torch.as_tensor(state, dtype=torch.float32)).argmax())


def train_step():
    batch = random.sample(replay, BATCH)
    s, a, r, s2, done = (torch.as_tensor(np.array(x), dtype=torch.float32) for x in zip(*batch))
    q = q_net(s).gather(1, a.long().unsqueeze(1)).squeeze(1)          # Q(s, a) for actions taken
    with torch.no_grad():
        target = r + GAMMA * target_net(s2).max(1).values * (1 - done)  # Bellman target
    loss = nn.functional.smooth_l1_loss(q, target)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()


steps, recent = 0, deque(maxlen=20)
best_avg, best_weights, best_episode = -1.0, None, 0
for episode in range(1, EPISODES + 1):
    state, _ = env.reset(seed=SEED + episode)
    total = 0
    while True:
        action = act(state)
        next_state, reward, terminated, truncated, _ = env.step(action)
        replay.append((state, action, reward, next_state, float(terminated)))
        state, total, steps = next_state, total + reward, steps + 1
        if len(replay) >= 1_000:
            train_step()
        if steps % TARGET_SYNC == 0:
            target_net.load_state_dict(q_net.state_dict())
        if terminated or truncated:
            break
    eps = max(EPS_MIN, eps * EPS_DECAY)
    recent.append(total)
    # RL training is unstable: performance can collapse after a good phase.
    # Keep a copy of the best network seen so far (like a checkpoint).
    if len(recent) == recent.maxlen and np.mean(recent) > best_avg:
        best_avg, best_episode = np.mean(recent), episode
        best_weights = {k: v.clone() for k, v in q_net.state_dict().items()}
    if episode % 25 == 0:
        print(f"episode {episode:3d} | average reward (last 20) {np.mean(recent):6.1f} | epsilon {eps:.2f}")

# Evaluate the BEST network with NO exploration
print(f"\nBest 20-episode average during training: {best_avg:.0f} (episode {best_episode})")
q_net.load_state_dict(best_weights)
eps = 0.0
scores = []
for i in range(10):
    state, _ = env.reset(seed=1_000 + i)
    total, done = 0, False
    while not done:
        state, reward, terminated, truncated, _ = env.step(act(state))
        total += reward
        done = terminated or truncated
    scores.append(total)
print(f"Greedy policy over 10 test episodes: average {np.mean(scores):.0f} steps (max 500)")
print("A random policy lasts about 20 steps.")
env.close()

# DQN is famous for learning Atari games from pixels (DeepMind, 2015).
# Look at the training log: the reward can rise, then drop again. Unstable
# training is normal in RL, which is why we keep the best checkpoint and why
# results vary between seeds. Improvements: Double DQN, Dueling DQN,
# prioritized replay, a smaller learning rate, or a slower target update.
