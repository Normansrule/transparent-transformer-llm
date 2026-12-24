<sub>[🔭 All angles](README.md) · lesson: [4 Transformer](../stages/04_transformer/) · math: [§4.5 LayerNorm](../math/04-backprop-through-the-transformer.md), [§4.7 residuals](../math/04-backprop-through-the-transformer.md) · try it: [angles explorer](https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/angles.html#residual) · [← 6 The MLP](06-mlp.md) · [next: 8 Gradient descent →](08-gradient-descent.md)</sub>

# 🔭 7 · The residual stream and layer normalisation

> **In one sentence:** every layer *adds* its output to a running vector instead of replacing it, which makes the network a step-by-step solver of a differential equation, a shared communication bus, an ensemble of many shallow paths, and a highway for gradients; layer normalisation keeps that vector on a sphere.

```math
\mathbf{x}_{\ell+1} = \mathbf{x}_\ell + f_\ell\big(\operatorname{LN}(\mathbf{x}_\ell)\big),
\qquad
\operatorname{LN}(\mathbf{x}) = \mathbf{g}\odot\underbrace{\frac{\mathbf{x} - \mu\mathbf{1}}{\sqrt{\sigma^2 + \epsilon}}}_{\hat{\mathbf{x}},\ \lVert\hat{\mathbf{x}}\rVert \approx \sqrt{d}} + \mathbf{b}
```

| lens | the same idea, in one line |
|---|---|
| 🗣️ plain words | a shared notebook every layer can read and add a note to, never erase |
| ⚛️ physics | one Euler step of an ordinary differential equation per layer |
| 💻 communication | a bus: layers read with linear maps and write by addition |
| 🎲 ensembles | the network behaves like many shallow networks voting |
| 🎛️ optimisation | the identity path lets gradients reach early layers undiminished |
| 📐 geometry | LayerNorm projects onto a sphere of radius $`\sqrt{d}`$ inside a hyperplane |
| 🔬 the logit lens | read the notebook after each layer: the prediction sharpens 27.7 → 1.59 → 0.46 bits |
| ⚖️ the critics | in a 2-block model the steps are not small at all |

## 🗣️ Plain words

Picture each token carrying a notebook of 64 numbers, the **residual stream**. Attention reads everyone's notebooks and writes a note; the MLP reads its own notebook and writes a note. Notes are *added*; nothing is ever erased. At the end, the final notebook is turned into scores for the next token. **Layer normalisation** (LayerNorm) is a habit of re-centring and re-scaling the notebook before reading it, so no layer is overwhelmed by numbers that have drifted large.

## ⚛️ Physics: a differential equation, one step at a time

Euler's method for $`\dfrac{d\mathbf{x}}{dt} = f(\mathbf{x}, t)`$ steps forward as $`\mathbf{x}(t + h) = \mathbf{x}(t) + h\,f(\mathbf{x}(t), t)`$. A residual layer has exactly this shape with $`h = 1`$, so a deep residual network is a discretised trajectory: E, and Haber and Ruthotto, proposed this view in 2017 [1, 2], and **neural ordinary differential equations** took the continuous limit literally [3]. Ideas from numerical analysis, such as stability of the step, then apply to network design.

## 💻 Communication: a shared bus

Elhage and colleagues describe the stream as a **communication channel** [4]. Every layer reads by a linear projection (after LayerNorm) and writes by adding. Because the output is linear in the stream apart from the final LayerNorm,

```math
\text{logits} \approx \operatorname{LN}\!\Big(\mathbf{x}_0 + \sum_{\ell}\text{attn}_\ell + \sum_{\ell}\text{mlp}_\ell\Big)\,W_E^{\top}
```

each layer's contribution to each token's score can be read off separately, **direct logit attribution**. Layers can also communicate privately by writing to directions that later layers read and the output ignores.

## 🎲 Ensembles of shallow paths

Unroll the additions and every combination of "skip this sublayer" or "go through it" is a path from input to output: with 4 sublayers here, $`2^4 = 16`$ paths. Veit, Wilber and Belongie found that deleting single layers from a trained residual network barely hurts it, while deleting one from a plain deep network ruins it: residual networks behave like ensembles of relatively shallow paths [5].

## 🎛️ Optimisation: a gradient highway

Differentiate one residual step:

```math
\frac{\partial \mathbf{x}_{\ell+1}}{\partial \mathbf{x}_\ell} = I + \frac{\partial f_\ell}{\partial \mathbf{x}_\ell}
\qquad\Rightarrow\qquad
\frac{\partial L}{\partial \mathbf{x}_\ell} = \frac{\partial L}{\partial \mathbf{x}_{L}}\prod_{k=\ell}^{L-1}\Big(I + \frac{\partial f_k}{\partial \mathbf{x}_k}\Big)
```

The product always contains the identity term, so the gradient from the loss reaches early layers directly. Without the $`I`$, it is a product of many matrices and tends to vanish or explode. This is why ResNets could be trained with over a hundred layers [6], and why the same idea appears earlier as the LSTM's additive "constant error carousel" [7] and in highway networks [8]. In code, a `+` in the forward pass becomes a copy of the gradient in the backward pass (`Block.backward` in `transformer.py`).

## 📐 Geometry: LayerNorm puts every vector on a sphere

Subtracting the mean removes the component along $`\mathbf{1} = (1, \dots, 1)`$, so $`\mathbf{x} - \mu\mathbf{1}`$ lies in the 63-dimensional hyperplane perpendicular to $`\mathbf{1}`$. Dividing by the standard deviation fixes the length, because

```math
\lVert \mathbf{x} - \mu\mathbf{1}\rVert^2 = d\,\sigma^2
\quad\Rightarrow\quad
\lVert\hat{\mathbf{x}}\rVert = \sqrt{d}\,\frac{\sigma}{\sqrt{\sigma^2 + \epsilon}} \approx \sqrt{64} = 8
```

So every normalised vector lives on a sphere of radius 8 inside that hyperplane, before the learned gain and bias stretch it. Measured: average length **7.9986**, never more than 0.003 from 8 (the small shortfall is $`\epsilon`$). Brody, Alon and Yahav showed this projection helps attention, for instance by making it easy for a query to attend equally to all keys [9]. From the statistics angle LayerNorm is just computing z-scores, per token, across features.

**Pre-norm vs post-norm.** The original transformer normalised *after* adding; this model, like GPT-2 and most since, normalises the input to each sublayer and leaves the stream itself un-normalised. Xiong and colleagues showed pre-norm keeps gradients well-behaved at the start of training and needs less learning-rate warm-up [10].

## 🔬 The logit lens: reading the notebook mid-way

nostalgebraist's **logit lens** decodes the stream after each layer as if it were the last: apply the final LayerNorm and the output layer early [11]. Measured on 2,336 held-out tokens:

| read after | bits per token | top guess agrees with the final answer |
|---|--:|--:|
| embeddings only (0 blocks) | **27.7** | 0% |
| block 1 | 1.59 | 70% |
| block 2 (the real output) | 0.458 | 100% |

The first row is a surprise worth understanding. With **weight tying**, the output layer is the embedding table, so decoding the raw embedding of token $`t`$ scores highest… token $`t`$ itself, because $`\mathbf{e}_t\cdot\mathbf{e}_t`$ is large. Measured: at **100%** of positions the depth-0 top guess is the current input token itself, and it is right 0% of the time, confidently so. One block later, the stream already beats a trigram model (1.38 bits) and agrees with the final answer 70% of the time: the prediction is refined layer by layer. The **tuned lens** fixes the first-layer distortion by learning a small translation per layer [12].

## ⚖️ The critics: these steps are not small

The differential-equation view assumes each layer makes a small change. `measure.py` measures the size of each write relative to the stream it is added to, $`\lVert f(\mathbf{x})\rVert / \lVert\mathbf{x}\rVert`$:

| sublayer | attention 0 | MLP 0 | attention 1 | MLP 1 |
|---|--:|--:|--:|--:|
| relative size of its write | 0.94 | **2.40** | 0.46 | 0.85 |

Block 0's MLP writes a vector 2.4 times longer than the stream it adds to: it overwrites far more than it nudges. With only two blocks there is no room for small steps. The ODE picture becomes more accurate in deep networks with many layers; here the "notebook" and "ensemble" pictures fit better.

## 🏛️ History

| year | step |
|:-:|---|
| 1997 | LSTM: an additive memory cell keeps gradients alive through time [7] |
| 2015 | highway networks [8]; ResNet wins ImageNet with 152 layers [6] |
| 2016 | layer normalisation [13]; ResNets as ensembles [5] |
| 2017–18 | residual networks as ODEs [1, 2, 3] |
| 2020 | pre-norm explained [10]; the logit lens [11] |
| 2021 | the residual stream as a communication channel [4] |

## 🧩 Misconceptions

- **"Each layer transforms the representation into a new one."** Each layer *adds* to a shared one; information written by layer 0 is still there at the end unless something cancels it.
- **"LayerNorm normalises across the batch."** That is batch normalisation. LayerNorm normalises each token's own 64 numbers.
- **"Deeper layers are always better guesses."** On average, yes; for individual tokens a middle layer can be right and a later one wrong.

## 🔗 Where the angles meet

The physics (⚛️), communication (💻), ensemble (🎲) and optimisation (🎛️) pictures all follow from one design choice, the `+`. Each predicts something testable: that layers can be removed (ensemble), that gradients survive (optimisation), that contributions can be attributed (bus), that small steps behave like a flow (physics). The measurements (🔬) confirm the first three here and show the fourth needs depth this model does not have.

## ✅ Check yourself

<details><summary>Why is the length of a LayerNorm output (before gain and bias) always about √d?</summary>

The sum of squared deviations equals $`d\sigma^2`$; dividing by $`\sigma`$ leaves $`\sqrt{d}`$.
</details>

<details><summary>Why does the logit lens at depth 0 predict the current token?</summary>

Weight tying makes the decoder the embedding table, and a vector's dot product with itself is usually larger than with any other row.
</details>

<details><summary>How many input-to-output paths does a network with 4 residual sublayers have?</summary>

$`2^4 = 16`$: each sublayer is either taken or skipped.
</details>

## 📚 References

1. ⚛️ **paper** · E, W. (2017). [A Proposal on Machine Learning via Dynamical Systems](https://doi.org/10.1007/s40304-017-0103-z). *Communications in Mathematics and Statistics.*
2. ⚛️ **paper** · Haber, E., Ruthotto, L. (2017). [Stable Architectures for Deep Neural Networks](https://arxiv.org/abs/1705.03341). *Inverse Problems.*
3. ⚛️ **paper** · Chen, R. T. Q. et al. (2018). [Neural Ordinary Differential Equations](https://arxiv.org/abs/1806.07366). *NeurIPS.*
4. 💻 **paper** · Elhage, N. et al. (2021). [A Mathematical Framework for Transformer Circuits](https://transformer-circuits.pub/2021/framework/index.html). *Anthropic.*
5. 🎲 **paper** · Veit, A., Wilber, M., Belongie, S. (2016). [Residual Networks Behave Like Ensembles of Relatively Shallow Networks](https://arxiv.org/abs/1605.06431). *NeurIPS.*
6. 🏛️ **paper** · He, K. et al. (2016). [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385). *CVPR.*
7. 🏛️ **paper** · Hochreiter, S., Schmidhuber, J. (1997). [Long Short-Term Memory](https://doi.org/10.1162/neco.1997.9.8.1735). *Neural Computation.*
8. 🏛️ **paper** · Srivastava, R. K., Greff, K., Schmidhuber, J. (2015). [Highway Networks](https://arxiv.org/abs/1505.00387).
9. 📐 **paper** · Brody, S., Alon, U., Yahav, E. (2023). [On the Expressivity Role of LayerNorm in Transformers' Attention](https://arxiv.org/abs/2305.02582). *Findings of ACL.*
10. 🎛️ **paper** · Xiong, R. et al. (2020). [On Layer Normalization in the Transformer Architecture](https://arxiv.org/abs/2002.04745). *ICML.*
11. 🔬 **article** · nostalgebraist (2020). [interpreting GPT: the logit lens](https://www.lesswrong.com/posts/AcKRB8wDpdaN6v6ru/interpreting-gpt-the-logit-lens). *LessWrong.*
12. 🔬 **paper** · Belrose, N. et al. (2023). [Eliciting Latent Predictions from Transformers with the Tuned Lens](https://arxiv.org/abs/2303.08112).
13. 🏛️ **paper** · Ba, J. L., Kiros, J. R., Hinton, G. E. (2016). [Layer Normalization](https://arxiv.org/abs/1607.06450).

<sub>[🔭 All angles](README.md) · [next: 8 Gradient descent →](08-gradient-descent.md)</sub>
