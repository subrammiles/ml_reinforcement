# Reinforcement learning

Runnable examples that build up reinforcement learning (RL) from the basic agent-environment loop to deep RL. Each lesson has:

- a script that prints its results and explains them in comments, and
- a `questions.md` with simple questions to check your understanding. Click an answer to reveal it.

Lessons 01–05 use only NumPy and small hand-written environments, so all the logic is visible. Lessons 06–07 use PyTorch and the CartPole environment from Gymnasium.

## Setup

```bash
python -m pip install numpy
# for lessons 06-07 (CPU-only PyTorch):
python -m pip install gymnasium
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```

Run a lesson from the repository root:

```bash
python 05-q-learning-vs-sarsa/cliff_walking.py
```

## Learning path

| Lesson | Key ideas | What you will see |
|---|---|---|
| `01-rl-basics` | Agent, environment, state, action, reward, policy, return, discount factor | A random policy reaches the goal 49% of the time; a good one 100% |
| `02-multi-armed-bandits` | Exploration vs. exploitation, epsilon-greedy, UCB, Thompson sampling, regret | Pure greedy finds the best arm 36% of the time; Thompson 87% |
| `03-mdp-dynamic-programming` | MDPs, V and Q values, Bellman equation, value iteration, policy iteration | The best action in every cell of a slippery grid, computed exactly |
| `04-monte-carlo-and-td` | Learning from experience without a model, Monte Carlo vs. TD(0), bootstrapping | TD reaches a lower error than Monte Carlo in the same number of episodes |
| `05-q-learning-vs-sarsa` | Tabular Q-learning and SARSA, on-policy vs. off-policy | Q-learning walks the cliff edge; SARSA takes the safe path |
| `06-deep-q-network` | DQN: neural-network Q values, experience replay, target network | CartPole balanced for hundreds of steps (about 40 seconds on a CPU) |
| `07-policy-gradient` | REINFORCE, learning the policy directly, baselines | CartPole again, with a policy network (about 70 seconds on a CPU) |

Deep RL training (06, 07) is noisy: the reward can rise and fall during training, and different random seeds give different results. Both scripts keep the best network seen during training, which is standard practice.

## Key terms

| Term | Meaning |
|---|---|
| State | What the agent observes about the situation |
| Action | A choice the agent can make |
| Reward | A number from the environment after each action; the only learning signal |
| Policy | The agent's rule for choosing actions |
| Return | Total (discounted) reward from now until the episode ends |
| Discount factor (gamma) | How much future rewards count compared with immediate ones (0 to 1) |
| Value V(s) | Expected return starting from state s |
| Q-value Q(s, a) | Expected return after taking action a in state s |
| Episode | One run from start to finish (e.g. one game) |
| Exploration | Trying actions to learn more, instead of the current best |

## Where to go next

- Gymnasium environments: `LunarLander`, `MountainCar`, `Taxi`, and Atari games.
- Ready-made algorithms: [Stable-Baselines3](https://stable-baselines3.readthedocs.io) (PPO, A2C, DQN, SAC).
- Book: *Reinforcement Learning: An Introduction* by Sutton and Barto (free online). Lessons 03–05 follow its classic examples.
