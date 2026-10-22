<p align="center"><a href="04-backprop-through-the-transformer.md">← 4 · Backpropagation through the transformer</a> &nbsp;·&nbsp; <a href="README.md">all chapters</a> &nbsp;·&nbsp; <a href="06-efficiency-math.md"><b>6 · LoRA and quantization →</b></a> &nbsp;·&nbsp; <a href="../angles/10-alignment.md">🔭 other angles</a></p>

# 5 · The mathematics of alignment

> The experiments are in [stage 8](../stages/08_alignment/) (8a to 8g). This chapter derives the losses they optimise and points to the line of code that computes each gradient.

## 5.1 Supervised fine-tuning: the same loss, masked

Given a prompt $`x`$ and a target answer $`y = (y_1, \dots, y_m)`$, the model factorises the probability of the answer token by token:

```math
\pi_\theta(y \mid x) = \prod_{t=1}^{m} \pi_\theta(y_t \mid x, y_{<t}),
\qquad
\log \pi_\theta(y \mid x) = \sum_{t=1}^{m} \log \pi_\theta(y_t \mid x, y_{<t}) .
```

SFT minimises $`-\log \pi_\theta(y \mid x)`$ averaged over answer tokens: exactly the masked cross-entropy of [chapter 3](03-softmax-and-cross-entropy.md#35-averaging-over-a-batch-with-a-mask), with mask 1 on the answer and 0 on the prompt. The sum $`\sum_t \log \pi_\theta(y_t \mid \dots)`$ over masked positions is [`sequence_logprob`](../transparent_transformer/loss.py), used by every method below.

## 5.2 The objective behind RLHF and DPO

Suppose a reward $`r(x, y)`$ says how good an answer is. We want answers with high reward, but not at any cost: a policy that drifts far from the sensible starting model $`\pi_{\text{ref}}`$ finds the reward's blind spots ([stage 8f](../stages/08_alignment/#8f-a-reward-model-and-spending-compute-at-answer-time)). So the standard objective adds a Kullback–Leibler (KL) penalty with strength $`\beta > 0`$:

```math
\max_{\pi}\ \ \mathbb{E}_{y \sim \pi(\cdot \mid x)}\bigl[r(x, y)\bigr] \;-\; \beta\, \mathrm{KL}\bigl(\pi(\cdot \mid x)\ \big\|\ \pi_{\text{ref}}(\cdot \mid x)\bigr),
\qquad
\mathrm{KL}(\pi \| \pi_{\text{ref}}) = \sum_y \pi(y)\log\frac{\pi(y)}{\pi_{\text{ref}}(y)} .
```

**Its exact solution.** Define $`Z(x) = \sum_y \pi_{\text{ref}}(y \mid x)\, e^{r(x,y)/\beta}`$ and $`\pi^*(y \mid x) = \pi_{\text{ref}}(y \mid x)\, e^{r(x,y)/\beta} / Z(x)`$. Then for any $`\pi`$,

```math
\begin{aligned}
\mathbb{E}_{\pi}[r] - \beta\,\mathrm{KL}(\pi \| \pi_{\text{ref}})
&= \sum_y \pi(y)\left[r(y) - \beta \log\frac{\pi(y)}{\pi_{\text{ref}}(y)}\right]
 = -\beta \sum_y \pi(y) \log\frac{\pi(y)}{\pi_{\text{ref}}(y)\, e^{r(y)/\beta}}\\
&= -\beta \sum_y \pi(y) \log\frac{\pi(y)}{\pi^*(y)\, Z}
 = -\beta\, \mathrm{KL}(\pi \| \pi^*) + \beta \log Z .
\end{aligned}
```

$`\beta \log Z`$ does not depend on $`\pi`$, and $`\mathrm{KL} \ge 0`$ with equality only at $`\pi = \pi^*`$. So **the optimum is $`\pi^*`$: the reference model, re-weighted by $`e^{r/\beta}`$.** Small $`\beta`$ chases reward; large $`\beta`$ stays close to $`\pi_{\text{ref}}`$.

## 5.3 The reward model: Bradley–Terry

People (or a constitution) rarely give absolute scores; they say which of two answers is better. The **Bradley–Terry model** turns scores into a probability of preference:

```math
P(y_w \succ y_l \mid x) = \sigma\bigl(r(x, y_w) - r(x, y_l)\bigr),
\qquad \sigma(u) = \frac{1}{1 + e^{-u}} .
```

Fitting $`r`$ to preference pairs by maximum likelihood minimises $`-\log \sigma(r_w - r_l)`$. [Stage 8f](../stages/08_alignment/#8f-a-reward-model-and-spending-compute-at-answer-time)'s reward model is linear in standardised features $`\tilde{\mathbf{f}}`$ (the frozen model's final vectors), with an L2 penalty:

```math
r(x, y) = \mathbf{w}^\top \tilde{\mathbf{f}}(x, y) + b,
\qquad
\mathcal{L}(\mathbf{w}) = \frac{1}{N}\sum_{\text{pairs}} -\log \sigma(d) + \frac{\lambda}{2} \lVert \mathbf{w} \rVert^2,
\qquad d = \mathbf{w}^\top (\tilde{\mathbf{f}}_w - \tilde{\mathbf{f}}_l) .
```

The bias $`b`$ cancels in $`d`$, so it is never learned. Using $`\tfrac{d}{du}[-\log \sigma(u)] = -(1 - \sigma(u))`$:

```math
\nabla_{\mathbf{w}} \mathcal{L} = -\frac{1}{N} \sum_{\text{pairs}} \bigl(1 - \sigma(d)\bigr)\,(\tilde{\mathbf{f}}_w - \tilde{\mathbf{f}}_l) + \lambda \mathbf{w}
```

line for line `g = -((1 - s)[:, None] * (zc - zr)).mean(0) + l2 * self.w` in [`reward_model.py`](../transparent_transformer/reward_model.py), with $`\lambda = 10^{-3}`$ and 800 steps of plain gradient descent at $`\eta = 0.05`$. Pairs the model already ranks confidently ($`\sigma(d) \approx 1`$) contribute almost nothing.

## 5.4 Direct Preference Optimization, derived

DPO (Rafailov et al., 2023) skips the separate reward model. Invert the optimum of §5.2 to express the reward through the optimal policy:

```math
r(x, y) = \beta \log \frac{\pi^*(y \mid x)}{\pi_{\text{ref}}(y \mid x)} + \beta \log Z(x) .
```

Substitute into Bradley–Terry. The awkward normaliser $`\beta \log Z(x)`$ is the same for both answers to the same prompt, so it **cancels in the difference**:

```math
P(y_w \succ y_l \mid x) = \sigma\!\left(\beta \log \frac{\pi^*(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log \frac{\pi^*(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)}\right).
```

Replace the unknown $`\pi^*`$ by the model being trained, $`\pi_\theta`$, and maximise the likelihood of the observed preferences:

```math
\boxed{\;
\mathcal{L}_{\text{DPO}} = -\,\mathbb{E}\left[\log \sigma(z)\right],
\qquad
z = \beta\Bigl[\bigl(\log \pi_\theta(y_w) - \log \pi_\theta(y_l)\bigr) - \bigl(\log \pi_{\text{ref}}(y_w) - \log \pi_{\text{ref}}(y_l)\bigr)\Bigr]
\;}
```

exactly `z = beta * ((logp[:B] - logp[B:]) - (ref_logp[:B] - ref_logp[B:]))` in [`alignment.py`](../transparent_transformer/alignment.py), with $`\beta = 0.2`$ by default and $`\pi_{\text{ref}}`$ a frozen copy of the SFT model.

**Its gradient.** $`\partial(-\log\sigma(z))/\partial z = -(1 - \sigma(z)) = -\sigma(-z)`$, and $`z`$ depends on $`\log\pi_\theta(y_w)`$ with coefficient $`+\beta`$ and on $`\log\pi_\theta(y_l)`$ with $`-\beta`$. Each $`\log \pi_\theta(y)`$ is a sum of log-softmax terms, whose gradient with respect to the logits at answer position $`t`$ is $`\mathbf{e}_{y_t} - \mathbf{p}_t`$ ([chapter 3](03-softmax-and-cross-entropy.md#34-the-gradient-probabilities-minus-the-answer)). So, for a batch of $`B`$ pairs,

```math
\frac{\partial \mathcal{L}_{\text{DPO}}}{\partial \mathbf{z}_t^{(w)}} = -\frac{\beta\,\sigma(-z)}{B}\,\bigl(\mathbf{e}_{y_t} - \mathbf{p}_t\bigr),
\qquad
\frac{\partial \mathcal{L}_{\text{DPO}}}{\partial \mathbf{z}_t^{(l)}} = +\frac{\beta\,\sigma(-z)}{B}\,\bigl(\mathbf{e}_{y_t} - \mathbf{p}_t\bigr),
```

which is `coef = [-(1 - sig) * beta, (1 - sig) * beta] / B` times `onehot - probabilities` in the code. The weight $`\sigma(-z)`$ is the probability the model currently gives to the **wrong** ordering: pairs it already gets right barely move it. And because only differences from $`\pi_{\text{ref}}`$ enter, a dispreferred answer is pushed down **relative to how likely the reference model found it**, which is what keeps DPO from wrecking everything else. [Stage 8](../stages/08_alignment/) records what happened when the rejected answers included the refusal sentence itself: the relative push lowered refusals everywhere.

## 5.5 Reinforcement learning: the log-derivative trick

[Stage 8g](../stages/08_alignment/#8g-reinforcement-learning-against-the-reward-model-with-and-without-a-leash) maximises $`J(\theta) = \mathbb{E}_{y \sim \pi_\theta}[R(y)]`$ directly. The reward is not differentiable (it is computed from sampled text), but its expectation is:

```math
\nabla_\theta J = \sum_y R(y)\, \nabla_\theta \pi_\theta(y)
= \sum_y R(y)\, \pi_\theta(y)\, \nabla_\theta \log \pi_\theta(y)
= \mathbb{E}_{y \sim \pi_\theta}\bigl[R(y)\, \nabla_\theta \log \pi_\theta(y)\bigr]
```

using $`\nabla \pi = \pi\, \nabla \log \pi`$. Sampling answers gives an unbiased estimate: **REINFORCE** (Williams, 1992).

**A baseline reduces the noise without adding bias.** For any $`b`$ that does not depend on the sampled $`y`$,

```math
\mathbb{E}_{y \sim \pi_\theta}\bigl[b\, \nabla_\theta \log \pi_\theta(y)\bigr] = b \sum_y \nabla_\theta \pi_\theta(y) = b\, \nabla_\theta \sum_y \pi_\theta(y) = b\, \nabla_\theta 1 = 0 ,
```

so $`\mathbb{E}[(R - b)\nabla \log \pi] = \nabla J`$. Using the **advantage** $`A = R - b`$ means only better-than-usual answers are reinforced.

**The KL leash as a reward term.** With the penalty of §5.2, each sampled answer gets

```math
R(y) = r_{\text{RM}}(y) - \beta\, \bigl(\log \pi_\theta(y) - \log \pi_{\text{ref}}(y)\bigr),
```

and $`\mathbb{E}_{y \sim \pi_\theta}[\log \pi_\theta(y) - \log \pi_{\text{ref}}(y)] = \mathrm{KL}(\pi_\theta \| \pi_{\text{ref}})`$: each sample's log-ratio is a one-sample estimate of the KL. (The samples are drawn at temperature 1 with no top-k or top-p, so they really come from $`\pi_\theta`$, as this requires.)

**What [`rlhf.py`](../transparent_transformer/rlhf.py) computes**, for $`B = 12`$ sampled answers:

```math
A_i = \frac{R_i - \bar{R}}{\operatorname{std}(R) + 10^{-6}},
\qquad
\mathcal{L} = -\frac{1}{B}\sum_{i=1}^{B} A_i \log \pi_\theta(y_i),
\qquad
\frac{\partial \mathcal{L}}{\partial \mathbf{z}_t^{(i)}} = \frac{A_i}{B}\,\bigl(\mathbf{p}_t - \mathbf{e}_{y_t}\bigr) .
```

Two honest caveats about this simple version. The batch mean $`\bar{R}`$ includes each sample's own reward, so it is not strictly independent of $`y_i`$, a small bias that shrinks as $`B`$ grows. Dividing by the standard deviation rescales the gradient from batch to batch. Both are common, practical choices; production systems use PPO, which adds a learned value baseline and limits how far each update can move the policy.

## 5.6 Check yourself

1. In DPO, why does $`Z(x)`$ never need computing? *(It is shared by both answers to the same prompt and cancels in the difference.)*
2. What happens to the DPO gradient on a pair with $`z = 5`$? *(It is scaled by $`\sigma(-5) \approx 0.007`$: almost nothing to learn.)*
3. Why may a baseline $`b`$ not depend on the sampled answer? *(The proof that its expected contribution is zero moves $`b`$ outside the sum over $`y`$.)*
4. As $`\beta \to \infty`$ in §5.2, what is the optimal policy? *($`\pi_{\text{ref}}`$ itself: $`e^{r/\beta} \to 1`$.)*

<p align="center"><a href="04-backprop-through-the-transformer.md">← 4 · Backpropagation through the transformer</a> &nbsp;·&nbsp; <a href="README.md">all chapters</a> &nbsp;·&nbsp; <a href="06-efficiency-math.md"><b>6 · LoRA and quantization →</b></a></p>
