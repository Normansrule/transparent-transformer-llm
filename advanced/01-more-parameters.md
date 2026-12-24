<p align="center"><a href="README.md">&larr; advanced track</a> &nbsp;&middot;&nbsp; <a href="README.md">advanced track</a> &nbsp;&middot;&nbsp; <a href="02-the-modern-block.md"><b>The modern block &rarr;</b></a></p>

# Advanced 1 · More parameters

> **The question:** big chat models have billions of parameters. Ours has 153,344. What do more parameters buy?

> [!TIP]
> **In 30 seconds**
>
> | goes in | comes out |
> |---|---|
> | the same recipe at six sizes, from 39 thousand to 2.8 million parameters, on a small text and on 40 times more | a small scaling study you can rerun |
>
> **The idea:** more parameters give a model more room. Room to learn, and room to memorise. They only help on new text when there is enough text to learn from. Size and data must grow together.
> **Think of it like** a bigger notebook. It helps when you have a lot to write down. It is wasted when you only have one page of notes.

## Where the parameters go

Each block holds about 12 × width² numbers. Attention has 4 × width², the MLP 8 × width². So:

- **Double the width, and each block gets 4 times bigger.**
- **Double the depth, and you only get twice as many blocks.**

The word table adds vocabulary × width. We train six sizes, all with GPT-2's recipe:

| size | blocks × width | parameters |
|---|:-:|--:|
| nano | 1 × 32 | 39,392 |
| micro | 2 × 48 | 96,576 |
| lesson (stages 1–12) | 2 × 64 | 153,344 |
| small | 3 × 96 | 415,584 |
| medium | 4 × 128 | 899,840 |
| large | 6 × 192 | 2,829,312 |

The [parameters explorer](https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/parameters.html) uses the same formula. It matches GPT-2, GPT-3 and LLaMA to the digit.

## The test: two texts, six sizes

Every size gets the same training loop as stage 6. It trains for up to 3,000 steps. Every 50 steps we check the loss on text it never trained on (the held-out loss). We stop when that stops improving, and keep the best version. Bigger models get a smaller learning rate, as is usual. The code is [`scaling.py`](../transparent_transformer/scaling.py).

We use two texts:

- **Weather text** (stage 6). A few hundred template sentences about 32 cities. Little to learn.
- **Eight old novels** by Austen, Carroll, Chesterton and Melville. They are free to use. `python data/get_books.py` downloads them (4.6 MB). That is 1.8 million tokens: 40 times more text, and far more varied. We hold out whole paragraphs to test on.

<!-- SCALE_TABLE -->
**Weather text** (44,742 training tokens):

| size | parameters | blocks × width | tokens per parameter | held-out loss | training loss | gap | best step |
|---|--:|:-:|--:|--:|--:|--:|--:|
| **nano** | 39,392 | 1 × 32 | 1.14 | **0.343** | 0.303 | +0.040 | 2,950 |
| micro | 96,576 | 2 × 48 | 0.46 | 0.356 | 0.282 | +0.074 | 1,750 |
| lesson | 153,344 | 2 × 64 | 0.29 | 0.358 | 0.317 | +0.041 | 950 |
| small | 415,584 | 3 × 96 | 0.11 | 0.352 | 0.295 | +0.057 | 950 |
| medium | 899,840 | 4 × 128 | 0.05 | 0.356 | 0.291 | +0.064 | 950 |
| large | 2,829,312 | 6 × 192 | 0.02 | 0.349 | 0.309 | +0.040 | 800 |

**Eight novels** (1,775,688 training tokens, their own 768-token tokenizer):

| size | parameters | blocks × width | tokens per parameter | held-out loss | training loss | gap | best step |
|---|--:|:-:|--:|--:|--:|--:|--:|
| nano | 39,392 | 1 × 32 | 45.08 | 4.000 | 4.014 | -0.013 | 3,000 |
| micro | 96,576 | 2 × 48 | 18.39 | 3.666 | 3.673 | -0.007 | 3,000 |
| lesson | 153,344 | 2 × 64 | 11.58 | 3.541 | 3.550 | -0.010 | 3,000 |
| small | 415,584 | 3 × 96 | 4.27 | 3.368 | 3.365 | +0.003 | 3,000 |
| medium | 899,840 | 4 × 128 | 1.97 | 3.278 | 3.267 | +0.011 | 3,000 |
| **large** | 2,829,312 | 6 × 192 | 0.63 | **3.186** | 3.161 | +0.025 | 3,000 |

Bold: the best size on held-out text. *Gap* = held-out minus training loss at the kept checkpoint: how much the model memorised.
<!-- /SCALE_TABLE -->

<!-- SCALE_TAKEAWAY -->
What the tables say:

- **With enough text, every step up in size helps.** On the novels the loss falls from 4.000 to 3.186. The biggest model is the best.
- **Nothing is memorised there.** Training loss and held-out loss stay within 0.03 of each other. Each model saw each token less than twice, too few times to memorise it. All six were still improving at the last step.
- **With little text, size buys nothing.** On the weather text, every size scores between 0.343 and 0.358. The smallest model is (just) the best. 39 thousand numbers are enough to learn a few hundred template sentences. What is left is pure chance, like which city comes next. No model can predict that. The bigger models only memorise, and stop improving after about 900 steps.
- **That is the main lesson of scaling.** Parameters and data must grow together. That is why big models train on trillions of words.

> [!NOTE]
> An earlier version used this repository's own pages as the second text. But those pages change as the repository grows, so the test could not be repeated exactly. The novels never change (a fingerprint checks them), and they are 13 times bigger.
<!-- /SCALE_TAKEAWAY -->

## How much text per parameter?

A rule of thumb from the Chinchilla study (Hoffmann et al., 2022): for a fixed amount of computing, the best model sees about **20 training tokens per parameter**.

| model | parameters | training tokens | tokens per parameter |
|---|--:|--:|--:|
| this lesson model | 153 thousand | 45 thousand, read about 34 times | 0.3 |
| GPT-3 (2020) | 175 billion | 300 billion | 1.7 |
| Chinchilla (2022) | 70 billion | 1.4 trillion | 20 |
| LLaMA 3 8B (2024) | 8 billion | about 15 trillion | about 1,900 |

LLaMA 3 goes far past 20 on purpose. A small model trained for longer costs more to train, but less to use. And a chat model is used billions of times.

**The cost of training** is about **6 × parameters × tokens** sums: 2 for the forward pass, 4 for the backward pass. That is about 10¹² for the lesson model, and 3 × 10²³ for GPT-3.

## What this test does not show

- Real scaling studies (Kaplan et al., 2020; Hoffmann et al., 2022) cover sizes a million times apart, with fresh text for every size. Ours covers 72 times, with one run per size. Treat small differences as noise.
- On the weather text, the lesson-sized run here scores a little worse than the shipped model (0.358 against 0.347). The shipped model's learning rate falls over 1,500 steps, not 3,000. At this size the schedule matters as much as the size.

## Run it

```bash
python -m transparent_transformer.scaling                  # weather text, about an hour (resumable)
python data/get_books.py                                   # once: the novels
python -m transparent_transformer.scaling --corpus books   # the novels, a few hours
python tools/make_advanced.py                              # update the tables here and the advanced lab
```

## Check yourself

<details><summary><b>A model's training loss keeps falling but its held-out loss has started rising. What is happening, and what are the two fixes?</b></summary>

> It is memorising the training text (overfitting). Stop at the best held-out checkpoint (early stopping, as here), or give it more data. A smaller model also helps when more data is not available.

</details>
