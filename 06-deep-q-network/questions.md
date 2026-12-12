# Questions: Deep Q-Networks

**1. Why use a neural network instead of a Q-table for CartPole?**

<details><summary>Answer</summary>

The state is four continuous numbers, so there are infinitely many states. A network takes the state as input and estimates Q for each action, and it generalises to states it has never seen.
</details>

**2. What is experience replay and why does it help?**

<details><summary>Answer</summary>

Transitions (state, action, reward, next state) are stored in a buffer and the network trains on random samples from it. Consecutive steps are very similar; random sampling breaks that correlation and reuses each experience many times.
</details>

**3. What is the target network for?**

<details><summary>Answer</summary>

It computes the targets r + γ·max Q(s′). It is a copy of the main network that is updated only every few hundred steps, so the targets stay steady instead of moving every time the main network changes.
</details>

**4. The network outputs Q(s) = [1.2, 3.4]. Which action does the greedy policy choose?**

<details><summary>Answer</summary>

Action 1 (push right), because 3.4 is the larger value.
</details>

**5. Why does epsilon start at 1.0 and decrease over time?**

<details><summary>Answer</summary>

At the start the network knows nothing, so acting randomly gathers useful experience. As the network improves, the agent relies more on what it has learned and explores less.
</details>

**6. In CartPole, what does an average reward of 500 mean?**

<details><summary>Answer</summary>

The pole stayed balanced for the maximum 500 steps in every episode: the task is solved.
</details>
