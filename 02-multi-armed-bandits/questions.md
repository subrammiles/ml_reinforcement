# Questions: multi-armed bandits

**1. What is the exploration vs. exploitation trade-off?**

<details><summary>Answer</summary>

Exploiting means choosing the action that currently looks best; exploring means trying other actions to learn more. You need both: only exploiting can lock onto a bad choice, only exploring wastes time on bad choices.
</details>

**2. With epsilon-greedy and epsilon = 0.1, how often does the agent pick a random arm?**

<details><summary>Answer</summary>

10% of the time. The other 90% it picks the arm with the highest estimated value.
</details>

**3. Why does the pure greedy strategy (epsilon = 0) do badly?**

<details><summary>Answer</summary>

It keeps pulling the first arm that gave a good result and never tests the others, so it can stay on a mediocre arm forever.
</details>

**4. An arm gave rewards 2, 4 and 6. What is its estimated value? Then it gives 8: what is the new estimate using the running-average update?**

<details><summary>Answer</summary>

Average of 2, 4, 6 = **4**. Update: 4 + (8 − 4) / 4 = **5**, which equals the average of all four rewards.
</details>

**5. What does UCB add to each arm's estimated value, and why?**

<details><summary>Answer</summary>

An exploration bonus that is large for arms tried only a few times and shrinks as an arm is tried more. Rarely tried arms get a chance even if their current estimate is low.
</details>

**6. Give two real-world problems that are bandit problems.**

<details><summary>Answer</summary>

For example: choosing which ad or headline to show (A/B testing), recommending products, picking the best treatment in an adaptive clinical trial.
</details>
