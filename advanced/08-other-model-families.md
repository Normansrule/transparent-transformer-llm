<p align="center"><a href="07-long-context.md">&larr; Long context</a> &nbsp;&middot;&nbsp; <a href="README.md">advanced track</a> &nbsp;&middot;&nbsp; <a href="09-the-flagship.md"><b>The flagship &rarr;</b></a></p>

# Advanced 8 · Other model families

> **The question:** is the transformer the only way to build a language model? What do the others do better, and what worse?

> [!TIP]
> **In 30 seconds**
>
> | goes in | comes out |
> |---|---|
> | the same novels, the same tokenizer and the same training for six kinds of model | their held-out loss, the memory each needs while writing, and how well each can copy |
>
> **The idea:** a transformer keeps every earlier token and looks back at them. A recurrent model keeps one small *state* and updates it after each token. That makes it cheap: its memory never grows. But it must squeeze the whole past into that state.
> **Think of it like** two students reading a book. One may flip back to any page. The other keeps notes on a single index card, and rewrites the card after each page.

## Four ways to remember the past

Every model here predicts the next token. They differ in what they keep of the text so far.

| family | what it keeps | the update, for each new token x |
|---|---|---|
| **count table** (n-gram, [stage 6](../stages/06_pretraining/)) | nothing but the last few tokens | look up what followed them in the training text |
| **recurrent network (RNN)** | one state vector h | h = tanh(x·Wx + h·Wh + b) |
| **long short-term memory (LSTM)** | a state h and a memory lane c | gates choose what to forget, store and show: c = f·c + i·g |
| **gated linear recurrence** (the idea behind Mamba) | one state h per block | h = a·h + (1 − a)·v, where the gate a comes from x |
| **transformer** ([stage 4](../stages/04_transformer/)) | every earlier token's key and value | attention looks back at all of them |

Some notes on each:

- **The RNN** is the oldest idea (Elman, 1990). The same weights are used at every step. That is its weak spot too. Going back one step multiplies the gradient by Wh and a tanh slope below 1. After many steps the gradient is nearly zero. This is the **vanishing gradient**: far-back tokens barely teach the model.
- **The LSTM** (Hochreiter and Schmidhuber, 1997) fixes this with a memory lane c. The lane is updated by *adding*, not by squashing. So gradients can travel far along it. A *forget gate* f decides how much of the lane to keep. We start its bias at 1, so the model keeps its memory by default. Google Translate's first neural system, in 2016, was built from LSTMs.
- **The gated linear recurrence** has no tanh inside the loop. The new state is just a mix of the old state and the new input. The gate a (between 0 and 1) depends on the token, so the model can decide what to keep. This is the core of Mamba (Gu and Dao, 2023) and its relatives, which call it a *state space model*. Because the update is linear, the whole text can be computed fast in parallel on a graphics card. Ours sits in a LLaMA-style block: the attention is swapped out, and the norms and the SwiGLU MLP stay ([advanced 2](02-the-modern-block.md)).

## Training: backpropagation through time

A recurrent model is trained like any other. Run the steps forward. Then walk back through them in reverse, from the last token to the first. Each weight is used at every step, so its gradient is the sum over all steps. This is called **backpropagation through time** (BPTT). It is the same chain rule as in [stage 7](../stages/07_backpropagation/), with one loop.

All three are in [`recurrent.py`](../transparent_transformer/recurrent.py), with the backward pass written out. `tests/test_recurrent.py` checks every gradient against numerical ones.

## Computing it in parallel: the scan

A loop reads token 1, then token 2, then token 3. A graphics card has thousands of cores, and a loop leaves almost all of them idle. Mamba's trick: two steps in a row are again one step of the same form.

> a₂·(a₁·h + b₁) + b₂ = (a₂·a₁)·h + (a₂·b₁ + b₂)

Two ways to use this, both in [`recurrent.py`](../transparent_transformer/recurrent.py), for the forward pass and for the gradients. Tests check that both give the same numbers as the loop.

- **The doubling scan** (`linear_scan`). Join each position with its neighbour, then with the position 2 back, then 4 back, and so on. After log₂ T rounds, every position has taken in everything before it. But every round touches almost every position.
- **The work-efficient scan** (`blelloch_scan`, Blelloch, 1990). Picture a tree over the positions. Going up, each node joins its two halves. Going down, each node tells its left half "here is everything before you", and its right half "everything before you, then your left half". Twice as many rounds, but no wasted joins.

Is it faster? Measured here:

<!-- SCAN_TABLE -->
| tokens | steps one after another: loop / doubling / work-efficient | arithmetic, × the loop: doubling / work-efficient | time on one CPU core: loop / doubling / work-efficient |
|--:|:-:|:-:|:-:|
| 64 | 64 / 6 / 12 | 7.5 / 4.0 | 5 / 7 / 8 ms |
| 256 | 256 / 8 / 16 | 10.5 / 4.0 | 36 / 48 / 32 ms |
| 1,024 | 1,024 / 10 / 20 | 13.5 / 4.0 | 166 / 218 / 215 ms |

One recurrence layer of width 64, forward and backward, 16 texts at once (median of 15 runs). A whole training step (loop / doubling / work-efficient): lesson-size recurrence: 67 / 73 / 60 ms; flagship: 1600 / 1821 / 1927 ms.
<!-- /SCAN_TABLE -->

- **Far fewer steps one after another:** 10 or 20 rounds instead of 1,024 steps for a 1,024-token text.
- **More arithmetic in total.** The doubling scan does 7 to 14 times the loop's arithmetic, more the longer the text. The work-efficient scan does 4 times, at any length.
- **On one CPU core, none of them wins clearly.** The three times stay within a factor of about 1.6 of each other, and which is fastest changes from row to row. One core does one thing at a time, so fewer rounds buy nothing, and NumPy's bookkeeping for each round costs about as much as the arithmetic saved. The loop stays the default.
- **On a graphics card, the rounds win.** Thousands of cores share the work of each round. Mamba uses a work-efficient scan like this one, written to stay in the card's fast memory.

The lesson: *parallel* is not the same as *less work*. It pays only when there are many workers.

## Measured: who predicts the novels best?

Each neural model has about 150 thousand parameters, like the lesson model. All train for the same 3,000 steps.

<!-- FAMILY_TABLE -->
| model | how it remembers the past | parameters | held-out loss, each run | average | memory while writing token 1,000 |
|---|---|--:|:-:|--:|--:|
| RNN (2 layers, width 120) | one state vector, squashed by tanh | 150,120 | 3.529, 3.532 | **3.531** | 480 bytes, fixed |
| LSTM (1 layer, width 96) | a state plus a gated memory lane | 147,936 | 3.469, 3.467 | **3.468** | 384 bytes, fixed |
| **gated linear recurrence (2 blocks, width 64)** | a state mixed by an input-dependent gate | 153,408 | 3.254, 3.250 | **3.252** | 256 bytes, fixed |
| transformer, GPT-2 style | keeps every earlier token and looks back | 153,344 | 3.528, 3.524 | **3.526** | 512 KB, grows (and it cannot read past 64) |
| transformer, LLaMA style | keeps every earlier token and looks back | 153,152 | 3.345, 3.330 | **3.338** | 256 KB, grows |

Same novels, same tokenizer, same 3,000 training steps of 16 pieces × 64 tokens, two runs each. Memory counts 16-bit numbers.
<!-- /FAMILY_TABLE -->

And the count tables, which need no training, just counting:

<!-- NGRAM_TABLE -->
| count table | numbers stored | held-out loss |
|---|--:|--:|
| 2-gram (looks at the last 1 token) | 78,889 | 3.925 |
| 3-gram (looks at the last 2 tokens) | 609,063 | 3.270 |
| 4-gram (looks at the last 3 tokens) | 1,685,563 | 3.177 |
| 5-gram (looks at the last 4 tokens) | 3,108,429 | 3.162 |
<!-- /NGRAM_TABLE -->

What the numbers say:

- **The gated recurrence wins among the neural models: 3.252.** It beats the LLaMA-style transformer (3.338) and the GPT-2-style one (3.526). The gate is the key: the plain RNN (3.531) only ties GPT-2's block, and the LSTM's gates help a bit (3.468).
- **It is also the thriftiest.** While writing, its whole memory is 256 bytes. The LLaMA-style transformer needs 256 bytes *per token* of text, so by token 1,000 it holds 256 KB. That gap is why Mamba-style models are attractive for very long texts.
- **A count table beats them all: 3.162 for the 5-gram.** But it stores 3.1 million numbers, 20 times more than the neural models. It also grows with every new text. And it knows nothing about a context it never saw. Neural models share what they learn between similar contexts. That is why they keep improving with size and data, and count tables do not.
- **Is 3,000 steps enough?** It is about 1.7 passes over the novels. The table below trains the two best neural models five times longer.

## Five times more training

<!-- FAMILY_LONGER -->
| model | at step 3,000 of 15,000 | best in 15,000 steps | at step |
|---|:-:|:-:|--:|
| gated linear recurrence | 3.366 | **3.072** | 14,750 |
| transformer, LLaMA style | 3.429 | **3.146** | 14,750 |
<!-- /FAMILY_LONGER -->

- **The order holds.** With five times the training, the gated recurrence reaches 3.072 and the transformer 3.146. Both now beat the 5-gram table (3.162).
- **Neither has stopped.** Both were still improving at the last step. The count table, in contrast, is done: it has counted everything there is.

## Where attention wins: copying

So why does every chat model still use attention? Try a task that needs exact memory. Show a model some random tokens, then the same tokens again. To predict the repeat, it must recall each token exactly. Attention can look back and copy. A recurrent model must have squeezed every token into its small state.

<!-- COPY_TABLE -->
| model | repeat 8 random tokens | repeat 32 random tokens |
|---|:-:|:-:|
| RNN (2 layers, width 120) | 3% | 3% |
| LSTM (1 layer, width 96) | 86% | 3% |
| gated linear recurrence (2 blocks, width 64) | 12% | 3% |
| transformer, GPT-2 style | 100% | 6% |
| transformer, LLaMA style | 100% | 100% |

Share of the repeated tokens predicted exactly, on 256 new test sequences. Each model was trained from scratch on this task for 1,500 steps. Tokens come from 32 symbols, so guessing gets about 3% right.
<!-- /COPY_TABLE -->

- **Only attention can copy 32 tokens.** The LLaMA-style transformer gets every one right. All three recurrent models are at chance. Their small state cannot hold 32 random tokens exactly.
- **8 tokens show the gap within the recurrent family.** The LSTM, with its separate memory lane, recalls 86%. The gated recurrence manages only 12%, and the plain RNN 3%.
- **Position encoding matters too.** The GPT-2-style transformer copies 8 tokens perfectly, but only 6% of 32. To copy, it must learn to look back exactly 32 places. With RoPE that is one pattern that works at every position. With a learned position table it must be learned separately at each position ([advanced 2](02-the-modern-block.md)).

On the novels, this skill barely shows. Our small models trained on stories never learned to copy random text at all. Large transformers do learn it: they grow *induction heads*, attention patterns that find the last time the current token appeared and copy what came next (Olsson et al., 2022). Exact recall from a long text, such as quoting a document or using a name from 50 pages back, is what chat models need it for.

## Reading past the training length

All models trained on 64-token pieces. Now they read 256 tokens of held-out text, with no extra training.

<!-- FAMILY_LONG -->
| model | positions 0–63 (trained) | 64–127 | 128–255 |
|---|:-:|:-:|:-:|
| RNN (2 layers, width 120) | 3.509 | 3.470 | 3.551 |
| LSTM (1 layer, width 96) | 3.439 | 3.418 | 3.492 |
| gated linear recurrence (2 blocks, width 64) | 3.225 | 3.173 | 3.267 |
| transformer, LLaMA style | 3.329 | 3.808 | 4.728 |

Average held-out loss over each band of positions; lower is better. The GPT-2-style transformer is missing: its position table stops at 64.
<!-- /FAMILY_LONG -->

- **The recurrent models barely notice.** Their state works the same way at step 200 as at step 20. Their loss stays within 0.05 of the trained range all the way to position 255.
- **The transformer falls apart: 3.33 → 4.73,** as in [advanced 7](07-long-context.md). It has never seen those positions.

## Putting it together: hybrids

Each family is good at something:

| | memory while writing | reading past the training length | exact copying | trains in parallel on a graphics card |
|---|:-:|:-:|:-:|:-:|
| RNN, LSTM | fixed, tiny | yes | weak | no: one step after another |
| gated linear recurrence (Mamba) | fixed, tiny | yes | weak | yes, because the update is linear |
| transformer | grows with the text | only with tricks ([advanced 7](07-long-context.md)) | strong | yes |

So the newest large models mix them. Jamba (AI21, 2024) uses one attention layer for every seven Mamba layers. NVIDIA's Nemotron-H models and others do something similar. The recurrent layers keep long texts cheap. The few attention layers keep exact recall.

## Other families you will meet

Not every language model writes left to right, one token at a time. A short field guide:

| family | how it works | known for |
|---|---|---|
| **encoder only** (BERT, 2018) | attention looks both left and right; trained to fill in hidden words | search, sorting and tagging text; not for writing |
| **encoder–decoder** (T5, 2019; the original transformer, 2017) | one stack reads the input, a second writes the output while looking at the first | translation and summaries |
| **decoder only** (GPT, LLaMA, Claude, this repository) | attention looks only left; predicts the next token | chat and writing |
| **RWKV** (2023) | a recurrent model written to train in parallel like a transformer | open models with fixed memory |
| **Mamba and hybrids** (2023 on) | gated linear recurrences, often mixed with some attention | very long texts at low cost |
| **mixture of experts** ([advanced 6](06-mixture-of-experts.md)) | a transformer whose MLPs are split into experts | more parameters for the same work per token |
| **diffusion language models** | write a rough draft of all tokens at once, then refine it in a few rounds | fast writing; still young |

More on these: [beyond the transformer](../understand/7-beyond-the-transformer.md), and the [Beyond page](https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/beyond.html).

## What this test does not show

- **Scale.** At billions of parameters, transformers have been the best single design so far. Mamba matches them on many tests at a few billion parameters, but falls behind on exact recall. Our small test cannot settle which is better at scale.
- **Speed on real hardware.** Our times are NumPy on one CPU (central processing unit) core. Real speed depends on graphics-card kernels written for each family.
- **Mamba itself.** Real Mamba adds a short convolution, a wider state per channel, and a careful parallel scan. Ours keeps only the core idea: an input-dependent gate on a linear state.

The [advanced lab](https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/advanced.html#families) shows all of this with charts, and a slider for the memory each model needs as the text grows.

## Run it

```bash
python data/get_books.py                               # once: the novels
python -m transparent_transformer.ngram --books        # count tables (a minute)
python -m transparent_transformer.recurrent            # RNN, LSTM, gated recurrence, 2 runs each (about 30 minutes)
python -m transparent_transformer.recurrent --copy     # the copy task (about 15 minutes)
python -m transparent_transformer.recurrent --longer   # five times more training (about 45 minutes)
python tools/make_advanced.py                          # put the numbers in this page and the lab
```

## Check yourself

<details><summary><b>A recurrent model with a 64-number state and a transformer with a KV cache both read a 10,000-token text. Which needs more memory, and how does each grow?</b></summary>

> The transformer. Its cache grows by one key and one value per layer for every token, so it is 10,000 times its per-token size. The recurrent state stays 64 numbers per layer, whatever the length.

</details>

<details><summary><b>Why can't a plain RNN learn much from a token 50 steps back?</b></summary>

> Each step back multiplies the gradient by the same weights and by a tanh slope below 1. After 50 steps it is close to zero: the vanishing gradient. The LSTM's added-up memory lane and the gated recurrence's linear update both let the gradient survive.

</details>

<details><summary><b>Why do Mamba-style hybrids keep a few attention layers?</b></summary>

> A fixed-size state cannot hold every detail of a long text, so recurrent layers are weak at exact recall, like the copy task. A few attention layers can look back and copy exactly. The recurrent layers keep the rest cheap.

</details>
