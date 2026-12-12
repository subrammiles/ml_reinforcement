# Questions: Q-learning and SARSA

**1. What does Q(s, a) represent?**

<details><summary>Answer</summary>

The expected total future reward from taking action a in state s and then acting well afterwards. The agent picks the action with the highest Q value.
</details>

**2. Write the update targets of SARSA and Q-learning. What is the one difference?**

<details><summary>Answer</summary>

SARSA: r + γ·Q(s′, a′), using the action a′ the agent will actually take next.
Q-learning: r + γ·max Q(s′, a), using the best possible next action.
The difference is "the next action actually taken" vs. "the best next action".
</details>

**3. Which algorithm is on-policy and which is off-policy? What does that mean?**

<details><summary>Answer</summary>

SARSA is on-policy: it learns the value of the policy it is actually following, exploration included. Q-learning is off-policy: it learns the value of the best (greedy) policy while following a different, exploring one.
</details>

**4. In Cliff Walking, why does SARSA choose the path far from the cliff?**

<details><summary>Answer</summary>

Because it accounts for its own random exploratory moves. Near the edge one random step costs −100, so the safe path has a better expected return for an agent that still explores.
</details>

**5. Q(s, right) = 2, reward = −1, max Q(s′) = 4, alpha = 0.5, gamma = 1. What is the new Q(s, right) after a Q-learning update?**

<details><summary>Answer</summary>

Target = −1 + 1 × 4 = 3. New Q = 2 + 0.5 × (3 − 2) = **2.5**.
</details>

**6. Why does a Q-table not work for games like chess or Atari?**

<details><summary>Answer</summary>

There are far too many states to store one row each, and the agent would never visit most of them. A neural network that estimates Q from the state's features is used instead (DQN, next lesson).
</details>
