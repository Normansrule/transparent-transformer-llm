<sub>[🔭 All angles](README.md) · lesson: [7 Backpropagation](../stages/07_backpropagation/) · math: [chapter 4](../math/04-backprop-through-the-transformer.md) · try it: [angles explorer](https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/angles.html#backprop) · [← 8 Gradient descent](08-gradient-descent.md) · [next: 10 Alignment →](10-alignment.md)</sub>

# 🔭 9 · Backpropagation

> **In one sentence:** backpropagation computes the gradient of the loss with respect to every parameter in one backward sweep, which is the chain rule organised as dynamic programming, reverse-mode automatic differentiation, the adjoint method weather forecasters use, and something the brain almost certainly does *not* do in this form.

```math
\frac{\partial L}{\partial \theta} = J_1^{\top} J_2^{\top} \cdots J_n^{\top}\, \nabla_{\mathbf{y}} L,
\qquad
\bar{\mathbf{x}}_{k-1} = J_k^{\top}\,\bar{\mathbf{x}}_{k}\quad(\text{one vector–Jacobian product per layer, from the loss backwards})
```

| lens | the same idea, in one line |
|---|---|
| 🗣️ plain words | pass the blame for the error backwards, layer by layer, to every weight |
| 📐 calculus | the chain rule, multiplied from the loss end so every product is a vector |
| 💻 algorithms | dynamic programming: share sub-results instead of summing over every path |
| 💻 automatic differentiation | reverse mode costs a few forward passes; forward mode costs one per parameter |
| ⚛️ physics and control | the adjoint (Lagrange multiplier) method of optimal control and weather forecasting |
| 🧠 brain and mind | biologically implausible as is; feedback alignment and other approximations |
| 💻 hardware | backward = 2 × forward multiplications; activations must be kept in memory |
| 🔬 measured | 983,040 FLOPs per token counted vs 920,064 from the 6P rule; forward mode would take ~3.5 hours |

## 🗣️ Plain words

The model made a prediction and the loss says how wrong it was. Which of the 153,344 numbers deserve the blame, and how much? Start at the end: the output scores were too high here and too low there. Each layer receives "how the loss would change if my output changed" and turns it into "how the loss would change if my *input* changed" and "if my *weights* changed". Pass the first to the layer below, keep the second. One sweep from top to bottom and every weight has its share of blame.

## 📐 Calculus: why multiply from the loss end

For a chain $`\mathbf{x}_0 \to \mathbf{x}_1 \to \cdots \to \mathbf{x}_n \to L`$, the chain rule gives a product of Jacobians. The order of multiplication does not change the answer but changes the cost enormously. Starting from the loss end, the running product is always a **vector** (the gradient $`\bar{\mathbf{x}}_k = \partial L/\partial \mathbf{x}_k`$), and each step is a cheap vector–Jacobian product. Starting from the input end, the running product is a full matrix. For a linear layer $`Y = XW`$ the vector–Jacobian products are just two matrix multiplications, never forming any Jacobian ([math §4.3](../math/04-backprop-through-the-transformer.md)):

```math
\bar{X} = \bar{Y}\,W^{\top}, \qquad \bar{W} = X^{\top}\,\bar{Y}
```

## 💻 Algorithms: dynamic programming over paths

The derivative of the loss with respect to an early variable is a **sum over all paths** through the computation graph of the product of local derivatives along each path. With residual connections the number of paths grows exponentially ([page 7](07-residual-stream.md): 16 paths through 4 sublayers here, $`2^{2N_L}`$ in general). Backpropagation never enumerates them: each node's $`\bar{\mathbf{x}}`$ is the sum of the gradients flowing into it, computed once and reused by every path that passes through it. That is dynamic programming, the same idea that makes shortest-path algorithms efficient. Olah's essay draws it out [1].

## 💻 Automatic differentiation: reverse versus forward

There are two ways to automate the chain rule [2]:

| mode | one pass gives | cost for all $`P`$ parameter derivatives of one loss |
|---|---|---|
| forward (dual numbers) | the derivative of *every output* with respect to *one input direction* | $`P`$ passes |
| reverse (backpropagation) | the derivative of *one output* with respect to *every input* | one forward + one backward pass |

A loss is one number and there are 153,344 parameters, so reverse mode wins by a factor of about $`P`$. Measured on this machine: forward mode would need 153,344 passes, about **3.5 hours** for one gradient; the backward pass takes about **60 milliseconds**. The cost of reverse mode is bounded by a small constant times the forward pass, whatever the number of parameters (the "cheap gradient principle" [2]).

TensorFlow's `GradientTape` and PyTorch's autograd are reverse mode: they record the forward pass, then play it backwards [16]. Stage 7 builds a 60-line `Tape` that does the same in NumPy and checks it against TensorFlow: the gradients agree to about 10⁻¹⁵.

## ⚛️ Physics and control: the adjoint method

Long before neural networks, engineers optimising rocket trajectories had the same problem: one cost, many control variables, a long chain of dynamics. The **adjoint method** introduces a Lagrange multiplier $`\boldsymbol\lambda_k`$ for each constraint $`\mathbf{x}_k = f_k(\mathbf{x}_{k-1})`$ and finds

```math
\mathcal{L} = L(\mathbf{x}_n) - \sum_k \boldsymbol\lambda_k^{\top}\big(\mathbf{x}_k - f_k(\mathbf{x}_{k-1})\big)
\quad\Rightarrow\quad
\boldsymbol\lambda_n = \nabla L,\quad \boldsymbol\lambda_{k-1} = J_k^{\top}\boldsymbol\lambda_k
```

The multipliers are exactly the backpropagated gradients [3]. LeCun gave this derivation of backpropagation in 1988, in "A theoretical framework for back-propagation". The same algorithm, under the name **4D-Var data assimilation**, adjusts the starting state of global weather models to fit millions of observations [4], and the adjoint method designs aircraft wings in computational fluid dynamics.

## 🧠 Brain and mind

Crick argued in 1989 that backpropagation is unrealistic as a model of the brain [5]. The objections:

- **Weight transport.** The backward pass uses $`W^{\top}`$, the same weights as the forward pass. Neurons would need to know the strengths of the synapses they project *to*.
- **Separate phases.** Errors are computed in a separate sweep after the forward pass.
- **Signed, precise error signals** would need to travel backwards through the same cells.

Partial answers: **feedback alignment** showed that random, fixed backward weights still let networks learn, because the forward weights come to align with them [6]. Lillicrap and colleagues review how the brain might approximate backpropagation with local signals [7]. Hinton's **forward-forward** algorithm drops the backward pass entirely [8]. None of these yet matches backpropagation at scale; how brains assign credit across many layers is open.

## 💻 Hardware: compute and memory

**Compute.** Every linear layer needs two matrix multiplications backwards (for $`\bar X`$ and $`\bar W`$) for each one forwards, so backward ≈ 2 × forward and one training step ≈ 3 × forward. With a forward pass of about $`2P`$ multiply-add operations per token, that gives the rule

```math
C_{\text{train}} \approx 6\,P\,D \qquad (P \text{ parameters}, D \text{ tokens})
```

Counted exactly for this model, including the attention-score multiplications the rule ignores: **983,040** FLOPs per token against $`6P =`$ **920,064**, within 7% ([math §4.10](../math/04-backprop-through-the-transformer.md)).

**Wall-clock time is another matter.** On the machine that built this page the backward pass took *less* time than the forward pass (ratio about 0.7). At this tiny size, time goes on GELU's `tanh`, softmax's `exp` and moving memory, not on multiplications. Counting FLOPs predicts time only when big matrix multiplications dominate, as they do in large models. (`python angles/measure.py` prints your machine's numbers.)

**Memory.** The backward pass needs the forward pass's intermediate values (each `Linear` keeps its input `self.x`). Training therefore needs far more memory than inference. **Gradient checkpointing** stores only some activations and recomputes the rest, trading about one extra forward pass for memory that grows like the square root of depth [9].

## 🏛️ History

| year | step |
|:-:|---|
| 1960–62 | Kelley, Bryson, Pontryagin: gradient and adjoint methods in optimal control |
| 1970 | Linnainmaa: reverse-mode automatic differentiation, in a master's thesis [10] |
| 1974 / 1982 | Werbos proposes applying it to neural networks |
| 1986 | Rumelhart, Hinton and Williams: "Learning representations by back-propagating errors" makes it famous [11] |
| 2010s | autodiff frameworks (Theano, TensorFlow, PyTorch, JAX) make it invisible; this repository writes it by hand |

Schmidhuber's annotated history traces the credit in detail [10].

## ⚖️ The critics

- **Credit is disputed.** The method was invented several times in different fields; who deserves credit is argued to this day [10].
- **"Biologically implausible"** (above) does not mean "wrong for machines": aeroplanes do not flap. It means backpropagation is not, by itself, a theory of how brains learn.

## 🔬 Measured on this model

| quantity | value |
|---|---|
| backward / forward matrix-multiply FLOPs | 2 exactly |
| training FLOPs per token, counted / 6P rule | 983,040 / 920,064 |
| forward-mode cost for one gradient | 153,344 passes, about 3.5 hours here |
| one backward pass, batch of 16 × 64 tokens | about 60 ms here |
| gradients checked by finite differences | relative error 5e-7 to 1e-4 ([math §4.11](../math/04-backprop-through-the-transformer.md)) |

## 🧩 Misconceptions

- **"Backpropagation is the learning algorithm."** It computes gradients. Gradient descent or Adam uses them ([page 8](08-gradient-descent.md)).
- **"Backprop is how the brain learns."** There is no evidence for it in this form.
- **"PyTorch does something more sophisticated."** It does the same vector–Jacobian products, generated automatically; [`transformer.py`](../transparent_transformer/transformer.py) writes them out by hand.

## 🔗 Where the angles meet

Calculus (📐) gives the formula, algorithms (💻) the efficient order, physics and control (⚛️) the same derivation via Lagrange multipliers decades earlier, and hardware (💻) the price: three forward passes of compute and a lot of memory. Neuroscience (🧠) is where the agreement stops.

## ✅ Check yourself

<details><summary>Why does reverse mode beat forward mode for training?</summary>

One output (the loss), many inputs (the parameters): reverse mode gets all input derivatives in one sweep; forward mode needs one sweep per input direction.
</details>

<details><summary>Where does the "6" in 6PD come from?</summary>

2 FLOPs per parameter per token forward (a multiply and an add), and twice that backwards: 2 + 4 = 6.
</details>

<details><summary>What is the "weight transport problem"?</summary>

Backpropagation sends errors back through the transpose of the forward weights, which would require neurons to know the strengths of synapses elsewhere.
</details>

## 📚 References

1. 💻 **article** · Olah, C. (2015). [Calculus on Computational Graphs: Backpropagation](https://colah.github.io/posts/2015-08-Backprop/).
2. 💻 **paper** · Baydin, A. G. et al. (2018). [Automatic Differentiation in Machine Learning: a Survey](https://arxiv.org/abs/1502.05767). *JMLR.* Covers forward and reverse modes, costs and history.
3. ⚛️ **reference** · [Adjoint state method](https://en.wikipedia.org/wiki/Adjoint_state_method).
4. ⚛️ **reference** · [Data assimilation](https://en.wikipedia.org/wiki/Data_assimilation), including 4D-Var in numerical weather prediction.
5. 🧠 **paper** · Crick, F. (1989). [The recent excitement about neural networks](https://doi.org/10.1038/337129a0). *Nature.*
6. 🧠 **paper** · Lillicrap, T. P. et al. (2016). [Random synaptic feedback weights support error backpropagation for deep learning](https://doi.org/10.1038/ncomms13276). *Nature Communications.*
7. 🧠 **paper** · Lillicrap, T. P. et al. (2020). [Backpropagation and the brain](https://doi.org/10.1038/s41583-020-0277-3). *Nature Reviews Neuroscience.*
8. 🧠 **paper** · Hinton, G. (2022). [The Forward-Forward Algorithm: Some Preliminary Investigations](https://arxiv.org/abs/2212.13345).
9. 💻 **paper** · Chen, T. et al. (2016). [Training Deep Nets with Sublinear Memory Cost](https://arxiv.org/abs/1604.06174).
10. 🏛️ **article** · Schmidhuber, J. [Who Invented Backpropagation?](https://people.idsia.ch/~juergen/who-invented-backpropagation.html) Linnainmaa (1970), Werbos and others.
11. 🏛️ **paper** · Rumelhart, D. E., Hinton, G. E., Williams, R. J. (1986). [Learning representations by back-propagating errors](https://doi.org/10.1038/323533a0). *Nature.*
12. 🗣️ **video** · Karpathy, A. (2022). [The spelled-out intro to neural networks and backpropagation: building micrograd](https://www.youtube.com/watch?v=VMj-3S1tku0).
13. 🗣️ **video** · 3Blue1Brown (2017). [Neural networks series, chapters 3–4: backpropagation](https://www.3blue1brown.com/topics/neural-networks).
14. 🗣️ **article** · IBM. [What is backpropagation?](https://www.ibm.com/think/topics/backpropagation) The four steps, the chain rule, learning rate and batches.
15. 🗣️ **video** · GeeksforGeeks. [Backward propagation in neural networks](https://www.geeksforgeeks.org/videos/backward-propagation-in-neural-networks/), with the article [Backpropagation in Neural Network](https://www.geeksforgeeks.org/machine-learning/backpropagation-in-neural-network/). Its 2-2-1 worked example is reproduced and checked in [stage 7](../stages/07_backpropagation/).
16. 💻 **tutorial** · GeeksforGeeks. [Back Propagation with TensorFlow](https://www.geeksforgeeks.org/deep-learning/back-propagation-with-tensorflow/). `tf.GradientTape` on Iris; stage 7's hand-made tape matches TensorFlow's gradients to machine precision.
17. 💻 **tutorial** · GeeksforGeeks. [Introduction to Tensor with TensorFlow](https://www.geeksforgeeks.org/python/introduction-tensor-tensorflow/). Rank, shape and dtype.

<sub>[🔭 All angles](README.md) · [next: 10 Alignment →](10-alignment.md)</sub>
