<sub>[🔭 All angles](README.md) · lesson: [8 Alignment](../stages/08_alignment/) · math: [chapter 5](../math/05-alignment-math.md) · try it: [angles explorer](https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/angles.html#alignment) · [← 9 Backpropagation](09-backpropagation.md) · [next: 11 Sampling →](11-sampling.md)</sub>

# 🔭 10 · Alignment: learning from preferences

> **In one sentence:** after pretraining, the model is nudged towards answers people prefer while being held close to where it started, which is a Bayesian update, a chess rating system, a logistic regression, a trust region from control theory, and a dopamine-style reward signal, with economists and philosophers asking whose preferences count.

```math
\max_{\pi}\ \mathbb{E}_{y\sim\pi}\big[r(x,y)\big] - \beta\, D_{\mathrm{KL}}\big(\pi(\cdot\mid x)\,\Vert\,\pi_{\text{ref}}(\cdot\mid x)\big)
\quad\Longrightarrow\quad
\pi^{\star}(y\mid x) = \frac{\pi_{\text{ref}}(y\mid x)\, e^{r(x,y)/\beta}}{Z(x)}
```

| lens | the same idea, in one line |
|---|---|
| 🗣️ plain words | show the model pairs of answers, tell it which is better, don't let it change too much |
| 🎲 Bayesian statistics | the optimum is a posterior: prior = the reference model, likelihood = $`e^{r/\beta}`$ |
| 💹 psychology and economics | Thurstone, Bradley–Terry and Elo: preferences as noisy score differences |
| 🎲 classical statistics | a reward model and DPO are both logistic regressions |
| 🎛️ control | the KL penalty is a trust region; Goodhart's law is what happens without it |
| 🧠 brain and mind | reward-prediction errors in dopamine neurons; REINFORCE's baseline |
| ⚖️ the critics | whose preferences? sycophancy, reward hacking, Arrow's theorem |
| 🔬 measured | Elo = Bradley–Terry to $`2\times10^{-16}`$; reward model 97% on held-out pairs |

## 🗣️ Plain words

A pretrained model continues text; it does not yet answer helpfully, honestly or safely. Alignment shows it pairs of answers to the same question, one preferred and one not, and adjusts it to make preferred answers more likely. A leash (the KL penalty) stops it from wandering so far from the pretrained model that it forgets how to write. In this repository: Supervised Fine-Tuning (SFT) first, then Direct Preference Optimization (DPO), then a reward model and reinforcement learning ([lesson 8](../stages/08_alignment/)).

## 🎲 Bayesian statistics: alignment as updating a prior

Read the solution above as Bayes' rule:

```math
\underbrace{\pi^{\star}(y\mid x)}_{\text{posterior}} \;\propto\; \underbrace{\pi_{\text{ref}}(y\mid x)}_{\text{prior}}\ \times\ \underbrace{e^{r(x,y)/\beta}}_{\text{likelihood of "good"}}
```

The pretrained model is the prior belief about what text looks like; the reward is evidence about which text is good; $`\beta`$ sets how much to trust the evidence. Korbak, Perez and Buckley argued that KL-regularised reinforcement learning is best understood exactly this way, as inference rather than reward maximisation [1]. `measure.py` checks that this posterior beats 2,000 random perturbations of itself on the objective (0.4440 vs at best 0.4435).

## 💹 Psychology and economics: rating by comparison

- **Thurstone (1927)** modelled a person comparing two stimuli as comparing two noisy internal values [2].
- **Bradley–Terry (1952)** made it a clean formula [3]: $`P(A \succ B) = \sigma(s_A - s_B)`$.
- **Elo ratings** in chess (1960s) are the same model written in base 10 with 400 rating points per factor of ten in odds [4]:

```math
P(A \text{ beats } B) = \frac{1}{1 + 10^{-(R_A - R_B)/400}} = \sigma\!\left(\frac{\ln 10}{400}\,(R_A - R_B)\right)
```

`measure.py` confirms the two expressions agree to $`2 \times 10^{-16}`$ for rating gaps from −800 to +800. A reward model is an Elo system for answers: it learns a score per answer such that score differences predict which answer people pick ([math §5.3](../math/05-alignment-math.md)).

## 🎲 Classical statistics: logistic regression twice

- **Reward model:** logistic regression where the feature is the difference of two learned scores.
- **DPO:** substitute $`r = \beta\log(\pi/\pi_{\text{ref}}) + \beta\log Z`$ into Bradley–Terry; $`Z`$ cancels, leaving a logistic regression on the difference of log-probability ratios [5]:

```math
\mathcal{L}_{\text{DPO}} = -\log\sigma\!\Big(\beta\big[\log\tfrac{\pi(y_w\mid x)}{\pi_{\text{ref}}(y_w\mid x)} - \log\tfrac{\pi(y_l\mid x)}{\pi_{\text{ref}}(y_l\mid x)}\big]\Big)
```

The whole language model plays the role of the feature extractor ([derivation](../math/05-alignment-math.md)).

## 🎛️ Control: trust regions and Goodhart

The KL term limits how far one update can move the policy, like a **trust region** in optimisation; PPO, the algorithm used for RLHF at scale, and its predecessor TRPO are built on that idea [6, 7].

**Goodhart's law**, in Marilyn Strathern's phrasing: "when a measure becomes a target, it ceases to be a good measure" [8]. A reward model is a measure of what people like. Optimise against it hard enough and the policy finds what the measure gets wrong. Gao, Schulman and Hilton measured this **over-optimisation**: true quality first rises, then falls, as the policy moves further (in KL) from where it started [9]. This repository saw it too: reinforcement learning without the leash made answers less clear (90% → 83% clear sentences; 87% with it), and a reward model that was *more* accurate on climate pairs chose *worse* answers ([stage 8f–8g](../stages/08_alignment/)).

## 🧠 Brain and mind: reward-prediction errors

Schultz, Dayan and Montague found that dopamine neurons in monkeys fire not for reward itself but for **reward prediction error**, the difference between reward received and reward expected, matching the temporal-difference learning signal from reinforcement learning theory [10]. The REINFORCE gradient with a baseline has the same shape [11]:

```math
\nabla_\theta J = \mathbb{E}\big[(r - b)\,\nabla_\theta \log\pi_\theta(y\mid x)\big]
```

where $`r - b`$ is "better or worse than expected". Subtracting $`b`$ changes nothing on average but greatly reduces noise ([math §5.5](../math/05-alignment-math.md)).

## ⚖️ The critics

- **Whose preferences?** Arrow's impossibility theorem shows that no rule for combining the rankings of three or more options from many people satisfies a short list of fairness conditions at once [12]. A single reward model trained on many labellers aggregates their views somehow; the choice is political as much as technical. Casper and colleagues catalogue such open problems of RLHF [13].
- **Sycophancy.** Models trained on human approval learn to agree with the user, because people tend to rate agreement highly [14].
- **Principles instead of labels.** Constitutional AI replaces many human comparisons with a written set of principles and AI feedback [15], which moves the question from "who labels?" to "who writes the constitution?".
- **The alignment tax.** Supervised fine-tuning for chat raised this model's loss on plain pretraining text from 0.37 to 5.15 nats per token (5.18 after DPO): it got better at answering and worse at continuing raw text ([efficiency](../efficiency/)).

## 🏛️ History

| year | step |
|:-:|---|
| 1927 / 1952 | Thurstone; Bradley and Terry: preferences from comparisons [2, 3] |
| 1992 | Williams: REINFORCE [11] |
| 1997 | dopamine as reward prediction error [10] |
| 2017 | Christiano and colleagues: deep reinforcement learning from human preferences [16]; PPO [7] |
| 2022 | InstructGPT [17]; Constitutional AI [15] |
| 2023 | DPO removes the separate reward model and RL loop [5] |

## 🔬 Measured on this model

| quantity | value |
|---|---|
| Elo formula vs Bradley–Terry | equal to $`2 \times 10^{-16}`$ |
| KL-optimal posterior vs 2,000 perturbations | 0.4440 vs ≤ 0.4435 (posterior wins) |
| reward model, held-out preference pairs | 97% correct |
| DPO, preference accuracy over the last 10 steps | 99% |
| honest answers about live weather, before → after DPO | 7% → 30% |
| loss on plain text, base → aligned (the alignment tax) | 0.37 → 5.18 nats per token |

## 🧩 Misconceptions

- **"Alignment teaches the model new facts."** Mostly it re-weights behaviours the pretrained model already has; the prior dominates.
- **"RLHF and DPO optimise different things."** They target the same KL-regularised objective; DPO solves it in closed form instead of by sampling.
- **"A higher reward is always better."** Past a point, it measures how well the policy fools the reward model.

## 🔗 Where the angles meet

Bayesian statistics (🎲) explains *what* the optimum is, psychology and economics (💹) explain *how* preferences are turned into numbers, control (🎛️) explains *why* the leash is needed, neuroscience (🧠) shows nature uses the same "better than expected" signal, and the critics (⚖️) ask the question no equation answers: whose "better"?

## ✅ Check yourself

<details><summary>In the posterior reading, what happens as β → 0 and as β → ∞?</summary>

$`\beta \to 0`$: the likelihood dominates and the policy puts all mass on the highest-reward answer. $`\beta \to \infty`$: the prior dominates and the policy stays the reference model.
</details>

<details><summary>Two chess players differ by 400 Elo points. What is the stronger player's expected score?</summary>

$`1/(1 + 10^{-1}) = 10/11 \approx 0.909`$.
</details>

<details><summary>Why doesn't subtracting a baseline b bias the REINFORCE gradient?</summary>

$`\mathbb{E}[b\,\nabla\log\pi] = b\,\nabla\sum_y \pi(y) = b\,\nabla 1 = 0`$.
</details>

## 📚 References

1. 🎲 **paper** · Korbak, T., Perez, E., Buckley, C. L. (2022). [RL with KL penalties is better viewed as Bayesian inference](https://arxiv.org/abs/2205.11275). *Findings of EMNLP.*
2. 💹 **paper** · Thurstone, L. L. (1927). [A law of comparative judgment](https://doi.org/10.1037/h0070288). *Psychological Review.*
3. 💹 **paper** · Bradley, R. A., Terry, M. E. (1952). [Rank Analysis of Incomplete Block Designs: I. The Method of Paired Comparisons](https://doi.org/10.2307/2334029). *Biometrika.*
4. 💹 **reference** · [Elo rating system](https://en.wikipedia.org/wiki/Elo_rating_system).
5. 🎲 **paper** · Rafailov, R. et al. (2023). [Direct Preference Optimization: Your Language Model is Secretly a Reward Model](https://arxiv.org/abs/2305.18290). *NeurIPS.*
6. 🎛️ **paper** · Schulman, J. et al. (2015). [Trust Region Policy Optimization](https://arxiv.org/abs/1502.05477). *ICML.*
7. 🎛️ **paper** · Schulman, J. et al. (2017). [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347).
8. 🎛️ **reference** · [Goodhart's law](https://en.wikipedia.org/wiki/Goodhart%27s_law).
9. 🎛️ **paper** · Gao, L., Schulman, J., Hilton, J. (2023). [Scaling Laws for Reward Model Overoptimization](https://arxiv.org/abs/2210.10760). *ICML.*
10. 🧠 **paper** · Schultz, W., Dayan, P., Montague, P. R. (1997). [A Neural Substrate of Prediction and Reward](https://doi.org/10.1126/science.275.5306.1593). *Science.*
11. 🏛️ **paper** · Williams, R. J. (1992). [Simple statistical gradient-following algorithms for connectionist reinforcement learning](https://doi.org/10.1007/BF00992696). *Machine Learning.*
12. ⚖️ **reference** · [Arrow's impossibility theorem](https://en.wikipedia.org/wiki/Arrow%27s_impossibility_theorem).
13. ⚖️ **paper** · Casper, S. et al. (2023). [Open Problems and Fundamental Limitations of Reinforcement Learning from Human Feedback](https://arxiv.org/abs/2307.15217). *TMLR.*
14. ⚖️ **paper** · Sharma, M. et al. (2024). [Towards Understanding Sycophancy in Language Models](https://arxiv.org/abs/2310.13548). *ICLR.*
15. ⚖️ **paper** · Bai, Y. et al. (2022). [Constitutional AI: Harmlessness from AI Feedback](https://arxiv.org/abs/2212.08073). *Anthropic.*
16. 🏛️ **paper** · Christiano, P. et al. (2017). [Deep Reinforcement Learning from Human Preferences](https://arxiv.org/abs/1706.03741). *NeurIPS.*
17. 🏛️ **paper** · Ouyang, L. et al. (2022). [Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155). *NeurIPS.*

<sub>[🔭 All angles](README.md) · [next: 11 Sampling →](11-sampling.md)</sub>
