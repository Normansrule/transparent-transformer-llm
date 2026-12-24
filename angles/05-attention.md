<sub>[🔭 All angles](README.md) · lesson: [5 Attention](../stages/05_attention_closeup/) · math: [chapter 4, §4.6](../math/04-backprop-through-the-transformer.md) · try it: [angles explorer](https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/angles.html#attention) · [← 4 Softmax](04-softmax-and-temperature.md) · [next: 6 The MLP →](06-mlp.md)</sub>

# 🔭 5 · Attention

> **In one sentence:** each token builds a weighted average of earlier tokens' values, weighted by how well its query matches their keys, which is a soft database lookup, a 1964 kernel-regression estimator, message passing on a graph, and the update rule of a modern Hopfield memory.

```math
\operatorname{Attn}(Q, K, V) = \operatorname{softmax}\!\left(\frac{QK^{\top}}{\sqrt{d_h}} + M\right) V,
\qquad M_{ij} = \begin{cases} 0 & j \le i \\ -\infty & j > i \end{cases}
```

| lens | the same idea, in one line |
|---|---|
| 🗣️ plain words | every token asks a question, every earlier token offers an answer, and the best matches are blended |
| 💻 databases | a dictionary lookup where keys match softly and you get a weighted mix of values |
| 🎲 statistics | Nadaraya–Watson kernel regression with an exponential kernel |
| 📐 geometry | dot products measure alignment; $`\sqrt{d_h}`$ keeps them at a sensible scale |
| 🕸️ graphs | message passing on a fully connected, causally ordered graph |
| ⚛️ physics | a modern Hopfield network: one attention step retrieves a stored pattern |
| 🧠 brain and mind | links to hippocampal memory models; not the same thing as human "attention" |
| 💻 hardware | cost grows with the square of the length; the KV cache dominates memory |
| ⚖️ the critics | attention weights are not explanations; quadratic cost motivates alternatives |
| 🔬 measured | equals kernel regression to $`9\times10^{-8}`$; heads use 2.5–3.1 bits vs 5.0 uniform |

## 🗣️ Plain words

Every token turns its vector into three: a **query** ("what am I looking for?"), a **key** ("what do I contain?") and a **value** ("what will I hand over?"). A token compares its query with the key of every earlier token; good matches get large weights, softmax makes the weights add to 1, and the token receives the weighted blend of values. The mask forbids looking at later tokens, so the model cannot cheat when predicting what comes next. Four **heads** do this side by side with smaller vectors (16 numbers each here), so different heads can learn different jobs.

## 💻 Databases: a soft dictionary

A Python dictionary returns the value whose key matches *exactly*. Attention returns a **weighted average** of all values, weighted by how *well* each key matches:

```math
\text{hard: } \mathbf{o} = \mathbf{v}_{j^{\star}},\ j^{\star} = \arg\max_j \mathbf{q}\cdot\mathbf{k}_j
\qquad
\text{soft: } \mathbf{o} = \sum_j \operatorname{softmax}_j\!\Big(\tfrac{\mathbf{q}\cdot\mathbf{k}_j}{\sqrt{d_h}}\Big)\,\mathbf{v}_j
```

The soft version is differentiable, so the model can *learn* what to store as keys and what to ask for. As the scores spread apart, the soft lookup approaches the hard one ([page 4](04-softmax-and-temperature.md), $`T \to 0`$).

## 🎲 Statistics: kernel regression

In 1964 Nadaraya and Watson independently proposed estimating a function from data points $`(x_i, y_i)`$ by a similarity-weighted average [1]:

```math
\hat f(x) = \frac{\sum_i K(x, x_i)\, y_i}{\sum_i K(x, x_i)}
```

Choose the kernel $`K(\mathbf{q}, \mathbf{k}) = \exp(\mathbf{q}\cdot\mathbf{k}/\sqrt{d_h})`$, the points' inputs as keys and their outputs as values, and this *is* attention. `measure.py` computes both on the real model's head 0 and they agree to $`9 \times 10^{-8}`$ (float32 rounding). Tsai and colleagues developed this view in detail [2]. In this language the $`\sqrt{d_h}`$ factor is a **bandwidth**: a larger bandwidth averages more broadly.

## 📐 Geometry

$`\mathbf{q}\cdot\mathbf{k} = \lVert\mathbf{q}\rVert\lVert\mathbf{k}\rVert\cos\theta`$: a key scores high when it points the same way as the query. If the 16 components of $`\mathbf{q}`$ and $`\mathbf{k}`$ were independent with variance 1, the dot product would have variance 16; dividing by $`\sqrt{16} = 4`$ brings it back to 1, so softmax neither saturates nor flattens at the start of training (derived and measured in [math §4.6](../math/04-backprop-through-the-transformer.md)).

The query and key matrices only ever appear as the product $`W_Q W_K^{\top}`$, a 64 × 64 matrix of rank at most 16 per head. Elhage and colleagues call this the **QK circuit** (what to attend to) and $`W_V W_O`$ the **OV circuit** (what to copy) [3].

## 🕸️ Graphs

Draw each token as a node, with an arrow from every earlier token to every later one. One attention layer is a round of **message passing**: each node gathers messages (values) from its neighbours, weighted by learned edge strengths. A graph neural network with attention weights on a complete graph is a transformer layer; the causal mask makes the graph a directed acyclic one [4].

## ⚛️ Physics: associative memory

Hopfield's 1982 network stored memories as low-energy states of a physical-style system and retrieved them by sliding downhill in energy [5]. Ramsauer and colleagues showed that a modern, continuous Hopfield network with energy

```math
E(\boldsymbol{\xi}) = -\operatorname{lse}\!\left(\beta, X^{\top}\boldsymbol{\xi}\right) + \tfrac12\boldsymbol{\xi}^{\top}\boldsymbol{\xi} + \text{const}
```

has the update rule $`\boldsymbol{\xi}^{\text{new}} = X\operatorname{softmax}(\beta X^{\top}\boldsymbol{\xi})`$, which is attention, and can store exponentially many patterns [6]. One attention step is one step of memory retrieval.

## 🧠 Brain and mind

- The **word** "attention" in psychology means selecting what to process; the transformer mechanism is better described as content-addressable memory read-out. Do not read too much into the shared name.
- Whittington, Warren and Behrens showed a transformer with a particular position encoding reproduces place cells and grid cells of the hippocampal formation, the brain's memory and navigation system [7].
- Kozachkov and colleagues proposed that networks of neurons and astrocytes could, in principle, compute something equivalent to attention [8]. These are hypotheses about possible mechanisms, not established neuroscience.

## 💻 Hardware

| quantity | formula | this model | GPT-3-sized (96 layers, $`d`$ = 12,288, 16-bit) |
|---|---|--:|--:|
| score matrix per head | $`T \times T`$ | 64 × 64 | 2,048 × 2,048 |
| KV cache per token | $`2 \cdot N_L \cdot d \cdot \text{bytes}`$ | 1,024 bytes (32-bit) | 4.7 MB |
| KV cache, full context | × $`T`$ | 64 KB | 9.7 GB at 2,048 tokens |

Compute and memory for the score matrix grow with $`T^2`$, which is why long contexts are expensive. **FlashAttention** computes exactly the same result in tiles that fit in fast on-chip memory, never writing the full $`T \times T`$ matrix out [9]. Replacing the exponential kernel by a product of feature maps, $`K(\mathbf{q},\mathbf{k}) = \phi(\mathbf{q})^{\top}\phi(\mathbf{k})`$, turns attention into a recurrent network with constant cost per token: **linear attention** [10], a bridge to the architectures in [understand/7](../understand/7-beyond-the-transformer.md).

## 🏛️ History

| year | step |
|:-:|---|
| 1964 | Nadaraya and Watson: kernel-weighted averages [1] |
| 1982 | Hopfield: memories as energy minima [5] |
| 2014 | Bahdanau, Cho and Bengio: attention lets a translator look back at the source sentence [11] |
| 2017 | Vaswani and colleagues: "Attention Is All You Need", no recurrence at all [12] |
| 2020–22 | modern Hopfield view [6]; FlashAttention [9]; induction heads found [13] |

## ⚖️ The critics

- **"Attention is not explanation"**: Jain and Wallace showed very different attention weights can give the same predictions [14]. **"Attention is not not explanation"**: Wiegreffe and Pinter showed those alternative weights are hard to find and that real weights do carry information [15]. Treat a heatmap as a clue, not a proof; causal tests such as [causal tracing](../interpretability/) are stronger.
- **Quadratic cost** is the main engineering argument against attention; state-space models and linear attention trade some quality for linear cost ([understand/7](../understand/7-beyond-the-transformer.md)).

## 🔬 Measured on this model

Average over 40 held-out windows, rows with at least 8 tokens of context:

| head | entropy (bits) | weight on previous token | weight on itself | weight on first token |
|---|--:|--:|--:|--:|
| block 0, head 0 | 2.59 | 14% | 5% | 1.2% |
| block 0, head 1 | 2.51 | **20%** | 7% | 0.8% |
| block 0, head 2 | 2.52 | 16% | 9% | 1.0% |
| block 0, head 3 | 2.64 | 12% | 3% | 1.7% |
| block 1, head 0 | 3.13 | 10% | 8% | 1.4% |
| block 1, head 1 | 3.11 | 6% | 6% | 1.9% |
| block 1, head 2 | 2.90 | 12% | 10% | 1.3% |
| block 1, head 3 | 2.76 | 8% | 6% | 1.4% |

- Uniform attention over the same rows would have 5.01 bits, about 32 equally weighted positions. The heads use $`2^{2.5}`$ to $`2^{3.1}`$, about **6 to 9 effective positions**: every head is focused.
- No head is a clean "previous-token head" (the best puts 20% there). Small models trained briefly often share jobs across heads.
- Large models often dump a lot of attention on the first token, an **attention sink** [16]. Here no head puts more than 2% there.
- Attention output = kernel regression to $`9 \times 10^{-8}`$.

## 🧩 Misconceptions

- **"Attention is where the model thinks."** Two thirds of each block's weights are in the MLP ([page 6](06-mlp.md)); attention moves information between positions, the MLP transforms it.
- **"Attention weights show what the model used."** They show where it read from, not how much what it read changed the answer.
- **"Each head has one human-readable job."** Some do (induction heads [13]); many mix jobs.

## 🔗 Where the angles meet

The database (💻), statistics (🎲), graph (🕸️) and physics (⚛️) views are four readings of one equation: a lookup, an estimator, a message, a memory recall. They suggest different modifications (a different kernel, a sparser graph, a different energy), which is how many attention variants were invented. Hardware (💻) explains which modifications matter in practice: the ones that avoid the $`T^2`$ memory traffic.

## ✅ Check yourself

<details><summary>What does attention become if all scores in a row are equal?</summary>

A plain average of the earlier values: kernel regression with an infinitely wide bandwidth.
</details>

<details><summary>Why is the KV cache 1,024 bytes per token here?</summary>

Keys and values (2) × 2 layers × 64 numbers × 4 bytes = 1,024.
</details>

<details><summary>Which equation turns attention into a recurrent network?</summary>

Replacing $`\exp(\mathbf{q}\cdot\mathbf{k})`$ by $`\phi(\mathbf{q})^{\top}\phi(\mathbf{k})`$ lets $`\sum_j \phi(\mathbf{k}_j)\mathbf{v}_j^{\top}`$ be kept as a running sum.
</details>

## 📚 References

1. 🎲 **reference** · [Kernel regression (Nadaraya–Watson)](https://en.wikipedia.org/wiki/Kernel_regression). Nadaraya (1964), Watson (1964).
2. 🎲 **paper** · Tsai, Y.-H. H. et al. (2019). [Transformer Dissection: A Unified Understanding of Transformer's Attention via the Lens of Kernel](https://arxiv.org/abs/1908.11775). *EMNLP.*
3. 📐 **paper** · Elhage, N. et al. (2021). [A Mathematical Framework for Transformer Circuits](https://transformer-circuits.pub/2021/framework/index.html). *Anthropic.*
4. 🕸️ **article** · Joshi, C. (2020). [Transformers are Graph Neural Networks](https://thegradient.pub/transformers-are-graph-neural-networks/). *The Gradient.*
5. ⚛️ **paper** · Hopfield, J. J. (1982). [Neural networks and physical systems with emergent collective computational abilities](https://doi.org/10.1073/pnas.79.8.2554). *PNAS.*
6. ⚛️ **paper** · Ramsauer, H. et al. (2021). [Hopfield Networks is All You Need](https://arxiv.org/abs/2008.02217). *ICLR.*
7. 🧠 **paper** · Whittington, J. C. R., Warren, J., Behrens, T. E. J. (2022). [Relating transformers to models and neural representations of the hippocampal formation](https://arxiv.org/abs/2112.04035). *ICLR.*
8. 🧠 **paper** · Kozachkov, L., Kastanenka, K. V., Krotov, D. (2023). [Building transformers from neurons and astrocytes](https://doi.org/10.1073/pnas.2219150120). *PNAS.*
9. 💻 **paper** · Dao, T. et al. (2022). [FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](https://arxiv.org/abs/2205.14135). *NeurIPS.*
10. 💻 **paper** · Katharopoulos, A. et al. (2020). [Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention](https://arxiv.org/abs/2006.16236). *ICML.*
11. 🏛️ **paper** · Bahdanau, D., Cho, K., Bengio, Y. (2015). [Neural Machine Translation by Jointly Learning to Align and Translate](https://arxiv.org/abs/1409.0473). *ICLR.*
12. 🏛️ **paper** · Vaswani, A. et al. (2017). [Attention Is All You Need](https://arxiv.org/abs/1706.03762). *NeurIPS.*
13. 📐 **paper** · Olsson, C. et al. (2022). [In-context Learning and Induction Heads](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html). *Anthropic.*
14. ⚖️ **paper** · Jain, S., Wallace, B. C. (2019). [Attention is not Explanation](https://arxiv.org/abs/1902.10186). *NAACL.*
15. ⚖️ **paper** · Wiegreffe, S., Pinter, Y. (2019). [Attention is not not Explanation](https://arxiv.org/abs/1908.04626). *EMNLP.*
16. 💻 **paper** · Xiao, G. et al. (2024). [Efficient Streaming Language Models with Attention Sinks](https://arxiv.org/abs/2309.17453). *ICLR.*
17. 🗣️ **video** · 3Blue1Brown (2024). [Attention in transformers, step-by-step (Deep Learning chapter 6)](https://www.3blue1brown.com/lessons/attention).
18. 🗣️ **article** · Alammar, J. [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/).

<sub>[🔭 All angles](README.md) · [next: 6 The MLP →](06-mlp.md)</sub>
