# Questions: Monte Carlo and TD learning

**1. What is the main difference between Monte Carlo and TD learning?**

<details><summary>Answer</summary>

Monte Carlo waits until the episode ends and uses the actual return. TD updates after every step, using the reward plus its current estimate of the next state's value.
</details>

**2. What does "bootstrapping" mean in TD learning?**

<details><summary>Answer</summary>

Updating an estimate using another estimate: the TD target r + γ·V(s′) uses V(s′), which is itself still being learned.
</details>

**3. Which method can learn in a task that never ends (no final step)? Why?**

<details><summary>Answer</summary>

TD. Monte Carlo needs the episode to finish to know the return; TD only needs the next step.
</details>

**4. V(B) = 0.4, the agent moves from B to C with reward 0, and V(C) = 0.5. With alpha = 0.1 and gamma = 1, what is the new V(B) under TD(0)?**

<details><summary>Answer</summary>

Target = 0 + 1 × 0.5 = 0.5. New V(B) = 0.4 + 0.1 × (0.5 − 0.4) = **0.41**.
</details>

**5. Why is the true value of state C exactly 0.5 in the random walk?**

<details><summary>Answer</summary>

C is in the middle, so by symmetry the walk is equally likely to exit right (+1) or left (0). The expected return is 0.5.
</details>

**6. What does a larger learning rate (alpha) do?**

<details><summary>Answer</summary>

Estimates move faster toward new targets, so learning is quicker at first, but the estimates stay noisier because each new episode changes them a lot.
</details>
