# Questions: MDPs and dynamic programming

**1. What does "Markov" mean in Markov Decision Process?**

<details><summary>Answer</summary>

The next state and reward depend only on the current state and action, not on the full history of how you got there. The current state contains everything needed to decide.
</details>

**2. What is the difference between V(s) and Q(s, a)?**

<details><summary>Answer</summary>

V(s) is the expected return from state s when following the policy. Q(s, a) is the expected return from taking action a in state s first, then following the policy. The best V(s) equals the largest Q(s, a).
</details>

**3. In the grid, the agent slips with probability 0.2. If it chooses "right", what are the possible actual moves?**

<details><summary>Answer</summary>

Right with probability 0.8, up with probability 0.1, and down with probability 0.1 (the two directions to the side).
</details>

**4. Why can value iteration and policy iteration not be used for most real problems?**

<details><summary>Answer</summary>

They need the full model: every transition probability and reward. Real environments (games, robots, markets) usually do not give you that, and the number of states can be enormous. That is why we learn from experience instead (Monte Carlo, TD, Q-learning).
</details>

**5. What happens to V(start) when gamma becomes smaller, and why?**

<details><summary>Answer</summary>

It goes down. The goal reward arrives several steps in the future, and a small gamma shrinks future rewards more, while the step costs arrive immediately.
</details>

**6. Write the Bellman optimality equation for V in words.**

<details><summary>Answer</summary>

The value of a state is the best, over all actions, of the expected immediate reward plus the discounted value of where you end up.
</details>
