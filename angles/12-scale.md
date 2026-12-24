<sub>[🔭 All angles](README.md) · side trip: [parameters explorer](https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/parameters.html) · math: [§4.9–4.10](../math/04-backprop-through-the-transformer.md) · try it: [angles explorer](https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/angles.html#scale) · [← 11 Sampling](11-sampling.md) · [back to all angles ↺](README.md)</sub>

# 🔭 12 · Scale: what changes when models get bigger

> **In one sentence:** loss falls as a smooth power law in parameters, data and compute, which physicists recognise as the signature of many small effects with a heavy-tailed distribution, economists read as a production function, engineers read as a memory-bandwidth problem, and critics read as a trend that cannot run forever.

```math
C \approx 6\,N\,D,
\qquad
L(N, D) = E + \frac{A}{N^{\alpha}} + \frac{B}{D^{\beta}}
\quad (E = 1.69,\ A = 406.4,\ B = 410.7,\ \alpha = 0.34,\ \beta = 0.28)
```

| lens | the same idea, in one line |
|---|---|
| 🗣️ plain words | more parameters, more data and more compute make loss fall predictably |
| ⚛️ physics | power laws; many "skills" with Zipf-like frequencies add up to a smooth curve |
| 💹 economics | a production function: for a fixed budget there is a best split between size and data |
| 💻 hardware | 16 bytes per parameter to train; inference is limited by memory bandwidth |
| 🧠 brain and mind | 86 billion neurons on about 20 watts; parameter counts are not synapse counts |
| 🌍 energy and society | training and serving cost electricity, water and money |
| ⚖️ the critics | "emergence" may be a measurement artefact; high-quality data is finite |
| 🔬 measured | this model: 10 tokens per parameter, 34 passes over its data, 1.4 × 10¹² FLOPs |

## 🗣️ Plain words

Kaplan and colleagues trained many language models of different sizes and found that loss falls along a straight line on a log–log plot as you add parameters, data or compute [1]. A straight line on a log–log plot is a **power law**: every tenfold increase buys the same *fractional* improvement. That predictability is why companies were willing to spend so much on bigger models: the result could be forecast before training began.

## 💹 Economics: the compute-optimal split

With a fixed compute budget $`C \approx 6ND`$ you can buy a bigger model trained on fewer tokens, or a smaller model trained on more. Hoffmann and colleagues ("Chinchilla") fitted the loss formula above to more than 400 training runs and minimised it under the budget constraint [2]. The answer: grow $`N`$ and $`D`$ in roughly equal proportion, about **20 training tokens per parameter**. Their 70-billion-parameter Chinchilla, trained on 1.4 trillion tokens, beat the 280-billion-parameter Gopher trained with the same compute.

The constant $`E = 1.69`$ is the fitted **irreducible loss**: Chinchilla's estimate of the entropy of its own training text under its own tokenizer ([page 3](03-next-token-prediction.md)). By this fit, no amount of scale goes below it; a 2024 replication of the fit found $`E \approx 1.82`$ [21].

**Data-constrained scaling.** When unique data runs out, repeating it helps less each time: Muennighoff and colleagues found up to about 4 passes are almost as good as fresh data, with rapidly diminishing returns after [3]. This model made **34 passes** over its training text; the [overfitting lesson](../stages/06_pretraining/) shows validation loss rising if training continues to 3,000 steps.

## ⚛️ Physics: why power laws?

Power laws appear wherever many effects at different scales add up: earthquakes, city sizes, word frequencies (Zipf, [page 1](01-tokens.md)). Two explanations for neural scaling laws:

- **Resolving a smooth function.** Bahri and colleagues relate the exponents to how finely the model can resolve the data's underlying structure, which depends on its intrinsic dimension [4].
- **Many quanta of skill.** Michaud and colleagues propose that a model learns many discrete pieces of knowledge ("quanta"), most useful ones first; if their usefulness follows a Zipf-like distribution, the total loss falls as a smooth power law even though each piece is learned abruptly [5].

Hestness and colleagues had already found power laws across translation, speech and images in 2017 [6].

## 💻 Hardware

**Training memory.** With 32-bit Adam, each parameter needs its value, its gradient and two moment estimates: 16 bytes, before activations. ZeRO-style sharding splits these states across many accelerators [7].

| | parameters | training state at 16 bytes per parameter |
|---|--:|--:|
| this model | 153,344 | 2.45 MB |
| a GPT-3-sized model | 175 billion | 2.8 TB, far beyond any single accelerator |

**Inference is bandwidth-bound.** Generating one token at small batch size reads every weight once but does only about two operations per weight, far below what an accelerator can compute per byte it reads (the **roofline** model [8]). Pope and colleagues analyse how batching, the KV cache and partitioning trade latency for throughput [9].

**Compute.** This model's 1.41 × 10¹² training FLOPs would take a modern accelerator well under a second; GPT-3's 3.14 × 10²³ is **2.2 × 10¹¹ times more** [10].

## 🧠 Brain and mind

The human brain has about 86 billion neurons [11] and on the order of 10¹⁴ synapses, and runs on about 20 watts, roughly 20% of the body's resting energy [12]. It is tempting to compare synapses with parameters. The comparison is weak: a synapse is a dynamic, stochastic biochemical machine, a neuron can be as complex as a multi-layer network ([page 6](06-mlp.md)), and the brain learns from far less text ([page 3](03-next-token-prediction.md)).

## 🌍 Energy and society

Patterson and colleagues estimated that training GPT-3 used about 1,287 MWh of electricity [13]; Strubell and colleagues raised the environmental and financial costs of large models in 2019 [14]. Sevilla and colleagues found the compute used by notable machine learning models doubled roughly every six months after 2010 [15]. Sutton's "Bitter Lesson" argues that methods which scale with computation have won over hand-built knowledge again and again [16].

## ⚖️ The critics

- **Emergence or measurement?** Wei and colleagues reported abilities that appear suddenly above some scale [17]. Schaeffer, Miranda and Koyejo showed many such jumps disappear when measured with a continuous metric instead of all-or-nothing accuracy [18].
- **Finite data.** Villalobos and colleagues estimated that the stock of high-quality public text could be used up within years at current growth [19].
- **Loss is not usefulness.** Scaling laws predict next-token loss; whether lower loss buys the abilities people want is a separate, empirical question.

## 🏛️ History

| year | step |
|:-:|---|
| 2017 | Hestness and colleagues: deep learning scaling is predictable [6] |
| 2019 | Sutton's "Bitter Lesson" [16] |
| 2020 | Kaplan and colleagues: scaling laws for language models [1]; GPT-3 [10] |
| 2022 | Chinchilla: about 20 tokens per parameter [2]; emergence debated [17, 18] |
| 2023 | data-constrained scaling [3]; the quantization model [5] |

## 🔬 Measured on this model

| quantity | value |
|---|---|
| parameters $`N`$ | 153,344 |
| training tokens seen $`D`$ (1,500 steps × 16 × 64) | 1,536,000 |
| tokens per parameter | **10.0** (Chinchilla: ~20) |
| passes over the 44,742 training tokens | **34.3** |
| training compute $`6ND`$ | 1.41 × 10¹² FLOPs |
| GPT-3's training compute, as a multiple | 2.2 × 10¹¹ |
| Adam training state | 2.45 MB |

The Chinchilla constants come from web text and do not apply to this synthetic corpus; plugging this model's $`N`$ and $`D`$ into them is meaningless. What transfers is the logic: this run is data-limited, not parameter-limited.

## 🧩 Misconceptions

- **"Bigger is always better."** For a fixed budget, too big a model trained on too little data is worse (Chinchilla beat Gopher).
- **"Parameters are like brain cells."** Neither a neuron nor a synapse corresponds to one parameter.
- **"Scaling laws predict abilities."** They predict loss on the training distribution.

## 🔗 Where the angles meet

Economics (💹) sets the optimisation problem, physics (⚛️) explains the shape of the curve, hardware (💻) and energy (🌍) set the real costs, neuroscience (🧠) offers a humbling efficiency benchmark, and the critics (⚖️) question whether the curve measures what we care about and how long the inputs last.

## ✅ Check yourself

<details><summary>If compute grows 100×, how should N and D grow under the Chinchilla rule?</summary>

Both about 10×, since $`C \approx 6ND`$ and the optimum keeps $`D/N`$ roughly constant.
</details>

<details><summary>Why does inference at batch size 1 underuse an accelerator?</summary>

Each weight is read once and used for about two operations; memory bandwidth, not arithmetic, sets the speed.
</details>

<details><summary>What does E = 1.69 in the Chinchilla formula represent?</summary>

The fitted irreducible loss: an estimate of the entropy of that training text, which, by the fit, no model can beat.
</details>

## 📚 References

1. 🏛️ **paper** · Kaplan, J. et al. (2020). [Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361).
2. 💹 **paper** · Hoffmann, J. et al. (2022). [Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556). *NeurIPS.* Chinchilla.
3. 💹 **paper** · Muennighoff, N. et al. (2023). [Scaling Data-Constrained Language Models](https://arxiv.org/abs/2305.16264). *NeurIPS.*
4. ⚛️ **paper** · Bahri, Y. et al. (2024). [Explaining Neural Scaling Laws](https://arxiv.org/abs/2102.06701). *PNAS.*
5. ⚛️ **paper** · Michaud, E. J. et al. (2023). [The Quantization Model of Neural Scaling](https://arxiv.org/abs/2303.13506). *NeurIPS.*
6. 🏛️ **paper** · Hestness, J. et al. (2017). [Deep Learning Scaling is Predictable, Empirically](https://arxiv.org/abs/1712.00409).
7. 💻 **paper** · Rajbhandari, S. et al. (2020). [ZeRO: Memory Optimizations Toward Training Trillion Parameter Models](https://arxiv.org/abs/1910.02054). *SC20.*
8. 💻 **paper** · Williams, S., Waterman, A., Patterson, D. (2009). [Roofline: an insightful visual performance model for multicore architectures](https://doi.org/10.1145/1498765.1498785). *Communications of the ACM.*
9. 💻 **paper** · Pope, R. et al. (2023). [Efficiently Scaling Transformer Inference](https://arxiv.org/abs/2211.05102). *MLSys.*
10. 🏛️ **paper** · Brown, T. et al. (2020). [Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165). GPT-3.
11. 🧠 **paper** · Azevedo, F. A. C. et al. (2009). [Equal numbers of neuronal and nonneuronal cells make the human brain an isometrically scaled-up primate brain](https://doi.org/10.1002/cne.21974). *Journal of Comparative Neurology.*
12. 🧠 **paper** · Raichle, M. E., Gusnard, D. A. (2002). [Appraising the brain's energy budget](https://doi.org/10.1073/pnas.172399499). *PNAS.*
13. 🌍 **paper** · Patterson, D. et al. (2021). [Carbon Emissions and Large Neural Network Training](https://arxiv.org/abs/2104.10350).
14. 🌍 **paper** · Strubell, E., Ganesh, A., McCallum, A. (2019). [Energy and Policy Considerations for Deep Learning in NLP](https://arxiv.org/abs/1906.02243). *ACL.*
15. 🌍 **paper** · Sevilla, J. et al. (2022). [Compute Trends Across Three Eras of Machine Learning](https://arxiv.org/abs/2202.05924).
16. 🌍 **article** · Sutton, R. (2019). [The Bitter Lesson](http://www.incompleteideas.net/IncIdeas/BitterLesson.html).
17. ⚖️ **paper** · Wei, J. et al. (2022). [Emergent Abilities of Large Language Models](https://arxiv.org/abs/2206.07682). *TMLR.*
18. ⚖️ **paper** · Schaeffer, R., Miranda, B., Koyejo, S. (2023). [Are Emergent Abilities of Large Language Models a Mirage?](https://arxiv.org/abs/2304.15004) *NeurIPS.*
19. ⚖️ **paper** · Villalobos, P. et al. (2022). [Will we run out of data? An analysis of the limits of scaling datasets in Machine Learning](https://arxiv.org/abs/2211.04325).
20. 🗣️ **video** · Karpathy, A. (2023). [Intro to Large Language Models](https://www.youtube.com/watch?v=zjkBMFhNj_g).
21. ⚖️ **paper** · Besiroglu, T. et al. (2024). [Chinchilla Scaling: A replication attempt](https://arxiv.org/abs/2404.10102).

<sub>[🔭 All angles](README.md) · [back to 1 Tokens ↺](01-tokens.md)</sub>
