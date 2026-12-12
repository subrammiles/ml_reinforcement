# Questions: RL basics

Try to answer each question before opening the answer.

**1. What are the four parts of the agent-environment loop?**

<details><summary>Answer</summary>

State → action → reward → next state. The agent sees a state, chooses an action, and the environment returns a reward and the next state. This repeats until the episode ends.
</details>

**2. How is reinforcement learning different from supervised learning?**

<details><summary>Answer</summary>

Supervised learning is given the correct answer for every example. In RL nobody gives the correct action: the agent only receives rewards, often delayed, and must discover good actions by trial and error.
</details>

**3. What is a policy?**

<details><summary>Answer</summary>

A rule for choosing an action in each state, for example "always go right" or "go right with probability 0.7". Learning in RL means improving the policy.
</details>

**4. The rewards of an episode are [-0.01, -0.01, 1.0]. What is the return with gamma = 0.5?**

<details><summary>Answer</summary>

G = -0.01 + 0.5 × (-0.01) + 0.25 × 1.0 = -0.01 - 0.005 + 0.25 = **0.235**.
</details>

**5. Why does the corridor give -0.01 for every step?**

<details><summary>Answer</summary>

A small step penalty makes shorter paths better than longer ones, so the agent is encouraged to reach the treasure quickly instead of wandering.
</details>

**6. Run the script. Why does the random policy reach the treasure only about half the time?**

<details><summary>Answer</summary>

It starts in the middle, three steps from both ends, and moves left or right with equal probability, so it is equally likely to fall into the pit first.
</details>
