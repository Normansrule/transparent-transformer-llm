<!-- NAV -->
<img src="../../assets/pipeline_07.svg" width="100%" alt="Map of the ten stages. You are at stage 7: backpropagation. A carriage carries the data in from the previous stage.">

<p align="center"><a href="../06_pretraining/">&larr; pretraining</a> &nbsp;&nbsp;&middot;&nbsp;&nbsp; stage 7 of 12 &nbsp;&nbsp;&middot;&nbsp;&nbsp; <a href="../08_alignment/"><b>next: alignment &rarr;</b></a></p>
<!-- /NAV -->

<!-- DO -->
<p align="center">
<a href="https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/#7"><img src="https://img.shields.io/badge/🧪%20try%20it%20live-in%20your%20browser-FFB238?style=for-the-badge" alt="🧪 try it live: in your browser"></a>
<a href="../../classroom/exercises/ex07.py"><img src="https://img.shields.io/badge/✍️%20build%20it-exercise%2007-6FE3B4?style=for-the-badge" alt="✍️ build it: exercise 07"></a>
<a href="../../notebooks/07_backpropagation.ipynb"><img src="https://img.shields.io/badge/📓%20the%20code,%20run-notebook-5CC8FF?style=for-the-badge" alt="📓 the code, run: notebook"></a>
<br><sub>go deeper: <a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/math/04-backprop-through-the-transformer.md">📐 the math</a> &middot; <a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/angles/09-backpropagation.md">🔭 other angles</a> &middot; <a href="https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/math.html#backprop">🧮 by hand, step by step</a> &middot; <a href="https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/3d.html#descent">🧊 in 3D</a> &middot; <a href="https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/train.html">🏋️ train your own</a> &middot; <a href="https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/flashcards.html#training">📇 flashcards</a> &middot; <a href="https://colab.research.google.com/github/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/notebooks/07_backpropagation.ipynb">▶ Colab</a></sub>
</p>
<!-- /DO -->

<!-- PREDICT -->
> [!IMPORTANT]
> **🎯 Predict before you read.** Suppose you wanted to know how each of the 153,344 weights affects the loss. How many times would you have to run the model if you tested them one at a time?
>
> Hold your answer in your head. You will check it at the bottom of the page.
<!-- /PREDICT -->

# Stage 7 &middot; Backpropagation

> **The question:** the model made a bad guess. Which of its 150 thousand weights are to blame, and by how much?

<!-- TLDR -->
> [!TIP]
> **In 30 seconds**
>
> | goes in | comes out |
> |---|---|
> | the loss: one number for how wrong the guess was | a gradient for every one of the 153,344 numbers |
>
> **The idea:** the chain rule, applied backwards layer by layer, tells each number how much it pushed the loss up or down.  
> **Think of it like** tracing the blame for a late delivery back through every hand-off.
<!-- /TLDR -->

<img src="../../assets/stage_07.svg" width="100%" alt="Animation in three phases. Amber arrows run forward through the layers. Coral arrows run backward from the loss. Then every layer flashes green as its weights update">

## The idea in one breath

For every weight `w`, we want one number: **if `w` were a tiny bit larger, how much would the loss change?** That number is the **gradient**, written `dLoss/dw`. Once we have it, learning is a one-liner:

```
w = w - learning_rate * dLoss/dw
```

## How to get 150 thousand gradients cheaply

The slow way: wiggle one weight, rerun the model, see what the loss did. Two forward passes per weight. Hopeless.

The fast way is **backpropagation**, which is the chain rule from calculus applied in reverse order:

1. The loss hands the last layer a message: *"this is how the loss changes when your **output** changes."*
2. That layer uses the message to compute the gradient of its **own weights**, and
3. passes a new message to the layer before it: *"this is how the loss changes when your **output**, which was my input, changes."*
4. Repeat until you reach the embedding table.

One backward pass, about the cost of two forward passes, gives **every** gradient at once.

```mermaid
flowchart RL
    LOSS["loss"] -- "dL/dlogits =<br/>probabilities - one_hot" --> UN["unembed"]
    UN -- "dL/dx" --> B2["block 2"]
    B2 -- "dL/dx" --> B1["block 1"]
    B1 -- "dL/dx" --> EMB["embedding table"]
```

## No magic in this repository

Frameworks such as PyTorch do this automatically ("autograd"), which is wonderful for research and terrible for understanding. Here every layer has a hand-written `backward()` directly under its `forward()`:

| layer | forward | backward (what it sends upstream) |
|---|---|---|
| Linear | `y = x W + b` | `dx = dy W^T` &nbsp; and &nbsp; `dW = x^T dy` |
| residual `+` | `y = x + f(x)` | the gradient is **copied** to both branches |
| softmax + cross-entropy | probabilities, then `-log p` | `probabilities - one_hot(correct)` |
| embedding lookup | pick rows | only the picked rows get gradient |

[`tests/test_gradients.py`](../../tests/test_gradients.py) compares these formulas against the slow wiggle method. They agree to about seven decimal places.

## Four steps, as IBM puts them

IBM's explainer splits training into four steps, and this repository does exactly these, 1,500 times:

1. **Forward pass:** make a prediction (stages 3 to 5).
2. **Loss:** measure how far off it is (stage 6).
3. **Backward pass:** start at the loss and go back layer by layer, using the **chain rule**. If `f(x) = A(B(x))`, the change in `f` is the change in `A` times the change in `B`. That gives a **gradient**: one number per weight and bias.
4. **Gradient descent:** move every weight a small step downhill. The **learning rate** sets the step. Too small is slow; too big overshoots.

IBM also makes the cost argument: testing a model with a million weights one weight at a time needs about 1,000,001 forward passes. Backpropagation needs one forward pass and one backward pass. Here, with 153,344 weights and a test that runs two passes per weight, that is 306,688 passes against about three passes' worth of work.

## Step by step: a network small enough to check by hand

Before 153,344 numbers, try 6. You can also step through it in the [math lab](https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/math.html#backprop), changing any number. This is the worked example from GeeksforGeeks' article *Backpropagation in Neural Network*: 2 inputs, 2 hidden units, 1 output, a sigmoid in every unit, no biases.

```text
inputs  x1 = 0.35, x2 = 0.7        target 0.5        learning rate 1
x1 -> h1: 0.2   x2 -> h1: 0.2      x1 -> h2: 0.3   x2 -> h2: 0.3      h1 -> out: 0.3   h2 -> out: 0.9
```

The four steps, with the numbers from [`backprop_by_hand.py`](../../transparent_transformer/backprop_by_hand.py) next to the article's:

| step | what is computed | article | this repository |
|---|---|--:|--:|
| 1. forward | h1 = sigmoid(0.2 × 0.35 + 0.2 × 0.7) | 0.5522 | 0.55231 |
| | h2 = sigmoid(0.3 × 0.35 + 0.3 × 0.7) | 0.5781 | 0.57811 |
| | out = sigmoid(0.3 × h1 + 0.9 × h2) | 0.665 | 0.66507 |
| 2. error | target − out | −0.165 | −0.16507 |
| 3. backward | output delta = out × (1 − out) × error | −0.0367 | −0.03677 |
| | h1 delta = h1 × (1 − h1) × 0.3 × output delta | −0.00273 | −0.00273 |
| | h2 delta = h2 × (1 − h2) × 0.9 × output delta | −0.0080 | −0.00807 |
| 4. update | h1 → out: 0.3 + 1 × output delta × h1 | 0.2797 | 0.27969 |
| | h2 → out: 0.9 + 1 × output delta × h2 | 0.8788 | 0.87874 |
| | x1 → h1: 0.2 + 1 × h1 delta × x1 | 0.19904 | 0.19905 |
| | x2 → h2: 0.3 + 1 × h2 delta × x2 | 0.29440 | 0.29435 |
| again | out after the update | 0.6595 | 0.65955 |

The error shrinks from −0.165 to −0.160 in one step. Repeat, and the output moves to the target.

Each **delta** is "how much the loss changes when this unit's input sum changes". The output delta comes from the error. Each hidden delta is the output delta, sent back along the weight that connects them, times the slope of the sigmoid. That is the chain rule, one layer at a time.

Two small notes, because checking numbers is the point. The article's h1 should be 0.5523: sigmoid(0.21) = 0.55231. And it rounded the h2 delta to −0.0080 before using it, so its last two weights differ from ours in the fourth decimal. Neither changes the story.

## What frameworks do: a tape

You will rarely write deltas by hand. Frameworks record every operation of the forward pass on a **tape**, then play the tape backwards, applying the chain rule at each step. This is *automatic differentiation*. GeeksforGeeks' *Back Propagation with TensorFlow* trains a small network on Iris flowers like this:

```python
with tf.GradientTape() as tape:          # 1. record the forward pass
    logits = model(X_train)
    loss_value = loss_fn(y_train, logits) # 2. the loss
grads = tape.gradient(loss_value, model.trainable_variables)        # 3. play the tape backwards
optimizer.apply_gradients(zip(grads, model.trainable_variables))   # 4. step downhill
```

[`backprop_by_hand.py`](../../transparent_transformer/backprop_by_hand.py) builds a `Tape` that does the same in about 60 lines of NumPy, so you can read every part. Each operation stores a small rule for sending gradients back to its inputs. When a value is used twice, it adds both shares.

- **It never sees a delta formula,** yet it gives the same new weights as the table above, to 12 decimals.
- **It gives the same gradients as TensorFlow,** to machine precision (differences below 10⁻¹⁵), on the classic example and on the article's Iris network: 4 inputs, 32 ReLU units, 3 outputs. [`check_with_tensorflow.py`](../../tools/check_with_tensorflow.py) checks this if you have TensorFlow; the rest of the repository does not need it.
- **Trained the article's way** (1,000 steps of gradient descent, learning rate 0.01), both reach the same loss, 0.1574, and get all 30 test flowers right. The article does not report a score; this is it.

The transformer's hand-written `backward()` functions above are the same idea, written out instead of recorded.

## Tensors: what flows through

GeeksforGeeks' *Introduction to Tensor with TensorFlow* calls a tensor "a multi-dimensional array used to store data". Three words describe one:

- **rank:** how many dimensions. A single number is rank 0, a list rank 1, a table rank 2, a stack of tables rank 3.
- **shape:** the size along each dimension.
- **dtype:** the kind of number, such as 32-bit floats or whole numbers.

Data is a *constant* (TensorFlow: `tf.constant`). A weight that training changes is a *variable* (`tf.Variable`). Here are real tensors from the lesson model, reading *What is Los Angeles like in summer?*:

| tensor | kind | rank | shape | dtype |
|---|---|:-:|---|---|
| token ids | data | 2 | (1 sentence, 9 tokens) | int64 |
| token table | weight | 2 | (768 tokens, 64 numbers) | float32 |
| one layer norm's gains | weight | 1 | (64) | float32 |
| residual stream after block 1 | activation | 3 | (1, 8 positions, 64) | float64 |
| attention weights, block 1 | activation | 4 | (1, 4 heads, 8, 8) | float64 |
| next-token scores | activation | 3 | (1, 8, 768) | float64 |
| loss | result | 0 | () | float64 |
| gradient of the token table | gradient | 2 | (768, 64) | float32 |

The model reads the first 8 tokens and predicts tokens 2 to 9, so the activations have 8 positions.

Two things to notice. Every gradient has exactly the shape of its weight: one number per weight. And the weights are 32-bit but the activations are 64-bit. Attention divides by `np.sqrt(16)`, a 64-bit NumPy number, and NumPy quietly promotes everything after it. The answers are correct, just slower and larger. TensorFlow refuses instead: adding a 32-bit tensor to a 64-bit one raises an error. That is why frameworks make you state the dtype.

## Run it

One training step in slow motion, including the wiggle check:

```bash
python stages/07_backpropagation/run.py
python -m transparent_transformer.backprop_by_hand   # the 2-2-1 example, the tape, Iris and the tensors above
pytest -q          # the proof that all the hand-written calculus is right
```

<!-- RUN:07_backpropagation -->
<details open>
<summary><b>Real output</b> from the model saved in this repository</summary>

```text
1. FORWARD   run the sentence through the model
             loss = 6.6120

2. BACKWARD  start from dLoss/dlogits = probabilities - one_hot(correct), walk back layer by layer
             weight matrix         shape         size of its gradient
             ln_f.g                (64,)         0.0491
             block1.mlp.down.W     (256, 64)     1.9421
             block1.attn.qkv.W     (64, 192)     0.5292
             block0.mlp.down.W     (256, 64)     2.0766
             block0.attn.qkv.W     (64, 192)     0.5947
             embed.tok             (768, 64)     3.1129

3. CHECK     is the hand-written calculus right? Wiggle ONE weight and measure the loss directly
             wiggle estimate  (loss(w+h) - loss(w-h)) / 2h = -0.010611
             backpropagation                                = -0.010610
             same answer. Backprop gets ALL 100,000+ gradients from one backward pass;
             wiggling would need two forward passes PER WEIGHT.

4. UPDATE    w = w - learning_rate * gradient, for every weight
             loss before 6.6120  ->  after 5.0352

That drop is learning. Pretraining is this step, repeated 1,500 times on different text.
->  python stages/08_alignment/run.py
```

</details>
<!-- /RUN -->

## Read the code

Every `backward()` in [`transparent_transformer/layers.py`](../../transparent_transformer/layers.py), [`transparent_transformer/attention.py`](../../transparent_transformer/attention.py) and [`transparent_transformer/transformer.py`](../../transparent_transformer/transformer.py). The optimizer that applies the gradients is [`transparent_transformer/optimizer.py`](../../transparent_transformer/optimizer.py). The small worked example, the tape and the tensor table are in [`transparent_transformer/backprop_by_hand.py`](../../transparent_transformer/backprop_by_hand.py).

## Sources and other explanations

- IBM, [What is backpropagation?](https://www.ibm.com/think/topics/backpropagation): the four steps, the chain rule, learning rate and batches, and the history (Rumelhart, Hinton and Williams, 1986).
- GeeksforGeeks, [Backward propagation in neural networks](https://www.geeksforgeeks.org/videos/backward-propagation-in-neural-networks/) (video), and the article behind it, [Backpropagation in Neural Network](https://www.geeksforgeeks.org/machine-learning/backpropagation-in-neural-network/): the worked example above.
- GeeksforGeeks, [Back Propagation with TensorFlow](https://www.geeksforgeeks.org/deep-learning/back-propagation-with-tensorflow/): `GradientTape` on Iris.
- GeeksforGeeks, [Introduction to Tensor with TensorFlow](https://www.geeksforgeeks.org/python/introduction-tensor-tensorflow/): rank, shape and dtype.
- More angles (calculus, algorithms, physics, history): [other angles on backpropagation](../../angles/09-backpropagation.md).

<!-- QUIZ -->
## Check yourself

*Your prediction from the top of the page: was it right? Now this one.*

**Why use backpropagation instead of wiggling each weight to see what happens?** &nbsp; Click an answer.

<details><summary>A. Wiggling gives wrong answers</summary>

> ❌ Not quite. Close this and try another one.

</details>

<details><summary>B. One backward pass yields every gradient; wiggling needs two forward passes per weight</summary>

> ✅ **Yes.** Both give the same numbers. The tests in this repository check exactly that. Backpropagation is just vastly cheaper.

</details>

<details><summary>C. Backpropagation needs no calculus</summary>

> ❌ Not quite. Close this and try another one.

</details>

**Your turn:** open [`classroom/exercises/ex07.py`](../../classroom/exercises/ex07.py), press the pencil icon to edit it right on GitHub (in your fork), fill in the function and commit; or run `python classroom/check.py` locally. [How the exercises work.](../../START_HERE.md#the-exercises-three-ways)
<!-- /QUIZ -->

---

### The hand-off

Forward, loss, backward, update, 1,500 times: that produced a base model that knows Los Angeles is sunny. It still will not answer a question. One more visit to the workshop.

## [Continue to stage 8: Alignment &rarr;](../08_alignment/)
