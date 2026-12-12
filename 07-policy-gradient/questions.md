# Questions: policy gradients

**1. What does the network output in REINFORCE, compared with DQN?**

<details><summary>Answer</summary>

REINFORCE outputs a probability for each action (the policy itself). DQN outputs a value Q for each action, and the policy is "pick the highest value".
</details>

**2. In one sentence, what does the REINFORCE update do?**

<details><summary>Answer</summary>

It makes actions that were followed by high returns more likely and actions followed by low returns less likely.
</details>

**3. Why does the agent sample its action instead of always taking the most likely one during training?**

<details><summary>Answer</summary>

Sampling is how it explores. If it always took the most likely action, it would never discover whether other actions are better. No epsilon is needed.
</details>

**4. What is a baseline, and why subtract it from the returns?**

<details><summary>Answer</summary>

A reference value (here the average return) that is subtracted from each return. The update then asks "was this better or worse than usual?" instead of using raw returns that are all positive, which makes learning much less noisy.
</details>

**5. Give one advantage of policy-gradient methods over Q-learning.**

<details><summary>Answer</summary>

They handle continuous actions naturally (e.g. a steering angle), and they can learn stochastic policies. Q-learning needs a max over actions, which is hard when actions are continuous.
</details>

**6. Which policy-gradient algorithm is commonly used to fine-tune large language models with human feedback?**

<details><summary>Answer</summary>

PPO (Proximal Policy Optimization), in RLHF (reinforcement learning from human feedback).
</details>
