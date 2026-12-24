<!-- NAV -->
<img src="../../assets/pipeline_06.svg" width="100%" alt="Map of the ten stages. You are at stage 6: pretraining. A carriage carries the data in from the previous stage.">

<p align="center"><a href="../05_attention_closeup/">&larr; attention closeup</a> &nbsp;&nbsp;&middot;&nbsp;&nbsp; stage 6 of 12 &nbsp;&nbsp;&middot;&nbsp;&nbsp; <a href="../07_backpropagation/"><b>next: backpropagation &rarr;</b></a></p>
<!-- /NAV -->

<!-- DO -->
<p align="center">
<a href="https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/#6"><img src="https://img.shields.io/badge/🧪%20try%20it%20live-in%20your%20browser-FFB238?style=for-the-badge" alt="🧪 try it live: in your browser"></a>
<a href="../../classroom/exercises/ex06.py"><img src="https://img.shields.io/badge/✍️%20build%20it-exercise%2006-6FE3B4?style=for-the-badge" alt="✍️ build it: exercise 06"></a>
<a href="../../notebooks/06_pretraining.ipynb"><img src="https://img.shields.io/badge/📓%20the%20code,%20run-notebook-5CC8FF?style=for-the-badge" alt="📓 the code, run: notebook"></a>
<br><sub>go deeper: <a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/math/02-gradient-descent.md">📐 the math</a> &middot; <a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/angles/03-next-token-prediction.md">🔭 other angles</a> &middot; <a href="https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/3d.html#landscape">🧊 in 3D</a> &middot; <a href="https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/train.html">🏋️ train your own</a> &middot; <a href="https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/flashcards.html#training">📇 flashcards</a> &middot; <a href="https://colab.research.google.com/github/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/notebooks/06_pretraining.ipynb">▶ Colab</a></sub>
</p>
<!-- /DO -->

<!-- PREDICT -->
> [!IMPORTANT]
> **🎯 Predict before you read.** Nobody wrote 'Los Angeles is sunny' as a labelled fact. How could a model learn it just by guessing the next word?
>
> Hold your answer in your head. You will check it at the bottom of the page.
<!-- /PREDICT -->

# Stage 6 &middot; Pretraining

> **The question:** where does a model's knowledge come from?

<!-- TLDR -->
> [!TIP]
> **In 30 seconds**
>
> | goes in | comes out |
> |---|---|
> | 188 thousand characters of text | the base model: 153,344 numbers that predict the next token |
>
> **The idea:** guess the next token, measure how wrong the guess was (the loss), nudge every number to be less wrong; repeat 1,500 times.  
> **Think of it like** learning a language by playing fill-in-the-next-word, over and over.
<!-- /TLDR -->

<img src="../../assets/stage_06.svg" width="100%" alt="Animation: the loss curve draws itself from 6.6 down towards 0.3 while sample outputs appear, going from random bytes to a correct sentence about Los Angeles">

## The idea in one breath

One game, played over and over: **here is some real text, guess the next token.**

```
the model sees :  The  weather  in  Los  Angeles  is  usually
it must predict:  weather  in  Los  Angeles  is  usually  sunny
                  (the same text, shifted left by one token)
```

There are no labels and no human teachers. The text is its own answer key. Yet to guess ` sunny` after *Los Angeles is usually*, the model has no choice but to store a fact about Los Angeles somewhere in its weights. Scale that up to a large slice of the internet and you get a model that has absorbed grammar, facts, styles and reasoning patterns, all as a side effect of next-token prediction.

## The loss: one number for "how wrong was that?"

`loss = -log(probability the model gave to the correct token)`

| the model gave the right token | loss |
|---|---|
| 100% | 0.00 |
| 50% | 0.69 |
| 1% | 4.61 |
| 1 in 768, a blind guess | **6.64** &larr; where training starts |

The curve above is the real training run of the model in this repository. The text on the right of the picture is what the model wrote at each checkpoint when asked to continue *The weather in Los Angeles is*.

## The training loop

```mermaid
flowchart LR
    B["grab a random batch<br/>of text"] --> F["1. forward<br/>stage 4"]
    F --> L["2. loss<br/>how surprised?"]
    L --> BW["3. backward<br/>stage 7"]
    BW --> U["4. update weights<br/>AdamW"]
    U --> B
```

## We tried training twice as long. It got worse.

| | 1,500 steps (**shipped**) | 3,000 steps |
|---|:-:|:-:|
| loss on the training text | 0.28 | **0.18** (better) |
| loss on held-out text it never trained on | **0.40** | 0.53 (worse) |

That gap is **overfitting**: after about 1,500 steps the extra training went into memorising the exact sentences in 188 thousand characters of text, not into anything that transfers to new sentences. Every serious training run watches the **validation loss** for exactly this moment. The two ways out are the ones the rest of this repository uses: **more data** (the [field trip](../../scrape/)) and stopping in time. Both logs are in [`artifacts/`](../../artifacts/): `pretrain_log.json` and `pretrain_log_3000steps.json`.

## A baseline from 1948: counting instead of learning

Before neural networks, a language model was a table of counts (Shannon 1948; AIMA chapter 23): to guess the next token, look up what followed the last *n*−1 tokens in the training text. [`ngram.py`](../../transparent_transformer/ngram.py) builds one on exactly this tokenizer, training text and held-out text, smoothed by mixing every order from uniform up to *n*−1 tokens of context.

| model | context it sees | held-out loss (every token, once) |
|---|:-:|:-:|
| guess uniformly | none | 6.64 |
| 1-gram (token frequencies) | 0 tokens | 4.83 |
| 2-gram | 1 token | 1.54 |
| 3-gram | 2 tokens | 0.85 |
| 5-gram (a table of 14,311 counts) | 4 tokens | 0.59 |
| **this transformer** (153,344 parameters) | **64 tokens** | **0.35** |

Counting gets most of the way on text this repetitive. The transformer wins by seeing further back and by sharing what it learns between similar contexts through its embeddings, which a count table cannot do. `python -m transparent_transformer.ngram` reproduces the table in about ten seconds and prints what the 2-gram and 4-gram write.

## Run it

See the game being played by an untrained model and by the trained one:

```bash
python stages/06_pretraining/run.py
```

<!-- RUN:06_pretraining -->
<details open>
<summary><b>Real output</b> from the model saved in this repository</summary>

```text
ONE TRAINING EXAMPLE = a piece of text and the same text shifted by one

   the model sees                    it must predict    untrained   trained
   'The'                             ' weather'              0.2%      1.7%
   'The weather'                     ' in'                   0.2%      0.6%
   'The weather in'                  ' Los'                  0.1%      0.0%
   'The weather in Los'              ' Angeles'              0.1%     99.8%
   '... weather in Los Angeles'      ' is'                   0.1%     99.8%
   '... in Los Angeles is'           ' usually'              0.1%     99.7%
   '... Los Angeles is usually'      ' sunny'                0.1%     98.5%
   '... Angeles is usually sunny'    ' and'                  0.1%    100.0%
   '... is usually sunny and'        ' warm'                 0.1%     99.9%
   '... usually sunny and warm'      '.'                     0.2%    100.0%

   (the two right-hand columns: probability each model gave to the CORRECT next token)

   untrained loss: 6.61    (ln(768) = 6.64 is pure guessing)
   trained loss  : 1.76

Look at ' sunny': the model had to learn a FACT about Los Angeles to win that round.
->  python stages/07_backpropagation/run.py
```

</details>
<!-- /RUN -->

Train the base model yourself. It takes about three minutes on one Central Processing Unit (CPU) core:

```bash
python -m transparent_transformer.pretrain
```

> [!TIP]
> **Field trip.** This model learned from made-up sentences. [`scrape/`](../../scrape/) shows how to collect real data from the web, retrain on it, and measure the difference.

## Read the code

[`transparent_transformer/pretrain.py`](../../transparent_transformer/pretrain.py) for the loop, [`transparent_transformer/loss.py`](../../transparent_transformer/loss.py) for cross-entropy, [`data/make_corpus.py`](../../data/make_corpus.py) to see every sentence the model was ever shown.

> [!IMPORTANT]
> The result of this stage is a **base model**. It is a text continuer, not an assistant. Ask it a question and it carries on writing weather documents. Stage 8 deals with that.

<!-- QUIZ -->
## Check yourself

*Your prediction from the top of the page: was it right? Now this one.*

**What labels does pretraining need?** &nbsp; Click an answer.

<details><summary>A. None: the next token in real text is the answer key</summary>

> ✅ **Yes.** Next-token prediction is self-supervised. That is why it scales to enormous amounts of text.

</details>

<details><summary>B. Humans label each sentence</summary>

> ❌ Not quite. Close this and try another one.

</details>

<details><summary>C. Correct answers to questions</summary>

> ❌ Not quite. Close this and try another one.

</details>

**Your turn:** open [`classroom/exercises/ex06.py`](../../classroom/exercises/ex06.py), press the pencil icon to edit it right on GitHub (in your fork), fill in the function and commit; or run `python classroom/check.py` locally. [How the exercises work.](../../START_HERE.md#the-exercises-three-ways)
<!-- /QUIZ -->

---

### The hand-off

Step 3 of that loop, "backward", was a single arrow in the diagram. It is the engine of all deep learning, so it gets its own stage.

## [Continue to stage 7: Backpropagation &rarr;](../07_backpropagation/)
