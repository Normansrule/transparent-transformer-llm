<!-- NAV -->
<img src="../../assets/pipeline_03.svg" width="100%" alt="Map of the ten stages. You are at stage 3: embedding. A carriage carries the data in from the previous stage.">

<p align="center"><a href="../02_tokenizer/">&larr; tokenizer</a> &nbsp;&nbsp;&middot;&nbsp;&nbsp; stage 3 of 12 &nbsp;&nbsp;&middot;&nbsp;&nbsp; <a href="../04_transformer/"><b>next: transformer &rarr;</b></a></p>
<!-- /NAV -->

<!-- DO -->
<p align="center">
<a href="https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/#3"><img src="https://img.shields.io/badge/🧪%20try%20it%20live-in%20your%20browser-FFB238?style=for-the-badge" alt="🧪 try it live: in your browser"></a>
<a href="../../classroom/exercises/ex03.py"><img src="https://img.shields.io/badge/✍️%20build%20it-exercise%2003-6FE3B4?style=for-the-badge" alt="✍️ build it: exercise 03"></a>
<a href="../../notebooks/03_embedding.ipynb"><img src="https://img.shields.io/badge/📓%20the%20code,%20run-notebook-5CC8FF?style=for-the-badge" alt="📓 the code, run: notebook"></a>
<br><sub>go deeper: <a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/math/04-backprop-through-the-transformer.md">📐 the math</a> &middot; <a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/angles/02-embeddings.md">🔭 other angles</a> &middot; <a href="https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/3d.html#cloud">🧊 in 3D</a> &middot; <a href="https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/flashcards.html#the-ten-stages">📇 flashcards</a> &middot; <a href="https://colab.research.google.com/github/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/notebooks/03_embedding.ipynb">▶ Colab</a></sub>
</p>
<!-- /DO -->

<!-- PREDICT -->
> [!IMPORTANT]
> **🎯 Predict before you read.** If you swapped the vectors for the words *sunny* and *cold*, would the model notice? What does that tell you about where meaning lives?
>
> Hold your answer in your head. You will check it at the bottom of the page.
<!-- /PREDICT -->

# Stage 3 &middot; Embedding

> **The question:** how can a plain id number carry meaning?

<!-- TLDR -->
> [!TIP]
> **In 30 seconds**
>
> | goes in | comes out |
> |---|---|
> | token ids | one list of 64 numbers (a vector) per token |
>
> **The idea:** each id looks up its own learned row in a table; tokens used alike end up with similar rows.  
> **Think of it like** a map where every word gets coordinates, and related words live in the same neighbourhood.
<!-- /TLDR -->

<img src="../../assets/stage_03.svg" width="100%" alt="Animation: each token id looks up a row in a table and becomes a strip of coloured cells, one cell per number in its vector">

## The idea in one breath

The model owns a table with one row per token: 768 rows, 64 numbers per row. **Embedding is a table lookup.** Token id 559 (` Angeles`) becomes row 559. That row of 64 numbers is called the token's **vector**, and from here on the model only ever works with vectors.

```
vector = token_table[id]  +  position_table[where the token sits]
```

| goes in | comes out |
|---|---|
| 11 integers, shape `(11,)` | 11 vectors of 64 numbers, shape `(11, 64)` |

## Why add a position vector?

The attention mechanism in stage 5 looks at all tokens at once, like a bag. Without position information, *dog bites man* and *man bites dog* would be the same bag. So a second learned table adds "I am token number 1", "I am token number 2", and so on.

## Where do the numbers come from?

They start random. Nobody designs them. During [pretraining](../06_pretraining/) they are nudged, a tiny bit per step, until they are useful for predicting the next token. A side effect: tokens that are used in similar ways drift toward similar vectors. The script below checks this on our trained model by asking which tokens are nearest to ` sunny` and ` cold`.

## Run it

```bash
python stages/03_embedding/run.py
```

<!-- RUN:03_embedding -->
<details open>
<summary><b>Real output</b> from the model saved in this repository</summary>

```text
embedding table : (768, 64)  = (vocab_size, d_model)   49,152 learned numbers
input           : (9,) integers
output          : (9, 64) floats

          'W' (id  87) -> [+0.09 +0.10 -0.24 -0.07 +0.15 +0.04 +0.25 -0.15 ...]
        'hat' (id 362) -> [-0.02 -0.07 -0.28 +0.16 -0.03 -0.06 +0.00 -0.07 ...]
        ' is' (id 262) -> [-0.15 -0.11 -0.02 +0.21 +0.26 -0.11 -0.09 +0.15 ...]
       ' Los' (id 598) -> [-0.15 -0.02 -0.25 -0.22 -0.23 +0.17 -0.24 +0.07 ...]

Nobody told the model what words mean. After training, tokens used in similar
places have ended up with similar vectors. Nearest neighbours by cosine similarity:

     ' sunny' ~ ' stormy' (0.53), ' cloudy' (0.48), ' rainy' (0.43), ' dry' (0.40), ' windy' (0.38)
      ' cold' ~ ' cool' (0.46), ' hot' (0.41), ' cloudy' (0.38), ' about' (0.36), ' very' (0.36)
    ' winter' ~ ' summer' (0.37), ' degrees' (0.35), 'ike' (0.30), ' People' (0.29), ' Oslo' (0.28)
     ' Tokyo' ~ ' Boston' (0.54), ' London' (0.51), ' Beijing' (0.50), ' Miami' (0.48), ' Seoul' (0.46)
        ' is' ~ ' usually' (0.31), ' Aires' (0.28), ' very' (0.26), ' nice' (0.25), ' from' (0.24)

->  python stages/04_transformer/run.py
```

</details>
<!-- /RUN -->

## Read the code

[`transparent_transformer/embedding.py`](../../transparent_transformer/embedding.py). The forward pass is two lines. The backward pass shows a neat fact: only the rows that were looked up receive any gradient.

<!-- QUIZ -->
## Check yourself

*Your prediction from the top of the page: was it right? Now this one.*

**What is an embedding, mechanically?** &nbsp; Click an answer.

<details><summary>A. A row looked up in a learned table</summary>

> ✅ **Yes.** Token id 559 simply selects row 559 of a 768 by 64 table. Training decides what the numbers are.

</details>

<details><summary>B. A dictionary definition of the word</summary>

> ❌ Not quite. Close this and try another one.

</details>

<details><summary>C. A compressed copy of the text</summary>

> ❌ Not quite. Close this and try another one.

</details>

**Your turn:** open [`classroom/exercises/ex03.py`](../../classroom/exercises/ex03.py), press the pencil icon to edit it right on GitHub (in your fork), fill in the function and commit; or run `python classroom/check.py` locally. [How the exercises work.](../../START_HERE.md#the-exercises-three-ways)
<!-- /QUIZ -->

---

### The hand-off

We have an **11 by 64 grid of numbers** called the **residual stream**. Each row knows what its token is and where it sits, but nothing about its neighbours. ` Angeles` does not yet know it follows ` Los`. Fixing that is the job of the transformer.

## [Continue to stage 4: The transformer &rarr;](../04_transformer/)
