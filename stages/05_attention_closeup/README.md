<!-- NAV -->
<img src="../../assets/pipeline_05.svg" width="100%" alt="Map of the ten stages. You are at stage 5: attention closeup. A carriage carries the data in from the previous stage.">

<p align="center"><a href="../04_transformer/">&larr; transformer</a> &nbsp;&nbsp;&middot;&nbsp;&nbsp; stage 5 of 12 &nbsp;&nbsp;&middot;&nbsp;&nbsp; <a href="../06_pretraining/"><b>next: pretraining &rarr;</b></a></p>
<!-- /NAV -->

<!-- DO -->
<p align="center">
<a href="https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/#5"><img src="https://img.shields.io/badge/🧪%20try%20it%20live-in%20your%20browser-FFB238?style=for-the-badge" alt="🧪 try it live: in your browser"></a>
<a href="../../classroom/exercises/ex05.py"><img src="https://img.shields.io/badge/✍️%20build%20it-exercise%2005-6FE3B4?style=for-the-badge" alt="✍️ build it: exercise 05"></a>
<a href="../../notebooks/05_attention_closeup.ipynb"><img src="https://img.shields.io/badge/📓%20the%20code,%20run-notebook-5CC8FF?style=for-the-badge" alt="📓 the code, run: notebook"></a>
<br><sub>go deeper: <a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/math/04-backprop-through-the-transformer.md">📐 the math</a> &middot; <a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/angles/05-attention.md">🔭 other angles</a> &middot; <a href="https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/flashcards.html#the-ten-stages">📇 flashcards</a> &middot; <a href="https://colab.research.google.com/github/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/notebooks/05_attention_closeup.ipynb">▶ Colab</a></sub>
</p>
<!-- /DO -->

<!-- PREDICT -->
> [!IMPORTANT]
> **🎯 Predict before you read.** The last token has to start the answer. Which earlier word do you think it will look at hardest: *weather*, *Los*, *Angeles*, or *?*
>
> Hold your answer in your head. You will check it at the bottom of the page.
<!-- /PREDICT -->

# Stage 5 &middot; Close-up: attention

> **The question:** how does one token find out what the other tokens are?

<!-- TLDR -->
> [!TIP]
> **In 30 seconds**
>
> | goes in | comes out |
> |---|---|
> | one vector per token | each vector, blended with what it needs from earlier tokens |
>
> **The idea:** every token asks a question (query), every earlier token advertises what it has (key), and the asker takes a weighted mix of their contents (value); it never looks ahead.  
> **Think of it like** a meeting, where you listen most to the people whose topic matches your question.
<!-- /TLDR -->

<img src="../../assets/stage_05.svg" width="100%" alt="Animation: arcs run from the final token back to earlier tokens. Thicker arcs mean more attention. The picture cycles through all eight attention heads">

## The idea in one breath

Every token makes three small vectors from its own vector:

| name | plain meaning |
|---|---|
| **Query (Q)** | "what am I looking for?" |
| **Key (K)** | "this is what I contain" |
| **Value (V)** | "this is what I will hand over if you pick me" |

A token compares its query with the key of every token **before it**. High match means high attention weight. It then collects a blend of their values, weighted by those scores. That blend is what gets added to the residual stream.

```mermaid
flowchart LR
    X["token vectors"] --> Q["Q = x W_q"] & K["K = x W_k"] & V["V = x W_v"]
    Q --> S["scores = Q K^T / sqrt(d_head)"]
    K --> S
    S --> M["causal mask:<br/>future = minus infinity"]
    M --> SM["softmax:<br/>each row sums to 1"]
    SM --> O["output = weights x V"]
    V --> O
```

## The causal mask, or why the model cannot cheat

When generating, the future does not exist yet. So during training the model is forbidden from looking ahead as well: every score for a later token is set to minus infinity before the softmax, which makes its weight exactly zero. In the heat map printed below, that is the empty upper-right triangle. [`tests/test_gradients.py`](../../tests/test_gradients.py) proves that changing a later token never changes an earlier prediction.

## All eight heads at once

<img src="../../assets/attention_grid.svg" width="100%" alt="Animation: eight small triangular heat maps, one per attention head, appearing one by one">

This is the picture you will see in research papers: one small matrix per head, rows looking, columns looked at. Two things jump out. Every matrix is a triangle, which is the causal mask made visible. And the heads are not copies of each other: some track the diagonal, some fixate on one token, one has found the city.

## What the heads learned here

In the model shipped here, **block 1, head 3** sends 51% of the final token's attention to ` Angeles`, and **block 2, head 2** sends 50% to ` is`. Nobody programmed that. Gradient descent found it because it lowers the loss. (If you retrain, the jobs may land on different heads.)

"Multi-head" means this whole mechanism runs four times in parallel on thinner slices of the vector, so different heads can specialise.

## Run it

This script recomputes one head **by hand in six lines of NumPy** and checks the result against the model.

```bash
python stages/05_attention_closeup/run.py
```

<!-- RUN:05_attention_closeup -->
<details open>
<summary><b>Real output</b> from the model saved in this repository</summary>

```text
recomputed block 1 / head 1 by hand. It matches the model exactly.

rows = the token doing the looking, columns = the token being looked at
the empty upper-right triangle is the causal mask: no token can see the future

        <|user|> |██
               W |░░▓▓
             hat |░░▒▒  
              is |▒▒  ░░  
             Los |  ▒▒      
         Angeles |      ▓▓    
            like |        ░░░░  
              in |          ██    
          summer |          ░░░░    
               ? |            ░░░░    
    <|assistant| |        ▒▒            

what the final token reads from, per head (it is about to write the answer):
   block 1 head 1: ' Los' 45%   ' Angeles' 14%   ' like' 11%
   block 1 head 2: 'W' 22%   ' Los' 22%   ' summer' 13%
   block 1 head 3: ' Angeles' 51%   'W' 30%   ' like' 5%
   block 1 head 4: ' is' 29%   '?' 27%   ' Angeles' 15%
   block 2 head 1: '<|assistant|>' 31%   ' summer' 27%   '?' 14%
   block 2 head 2: ' is' 37%   ' like' 13%   'hat' 10%
   block 2 head 3: '?' 27%   ' Los' 22%   'W' 20%
   block 2 head 4: 'W' 23%   '<|assistant|>' 14%   ' Los' 13%

->  python stages/06_pretraining/run.py
```

</details>
<!-- /RUN -->

## Read the code

[`transparent_transformer/attention.py`](../../transparent_transformer/attention.py) for attention, [`transparent_transformer/layers.py`](../../transparent_transformer/layers.py) for the Multi-Layer Perceptron (MLP), layer norm and the Gaussian Error Linear Unit (GELU) activation.

<!-- QUIZ -->
## Check yourself

*Your prediction from the top of the page: was it right? Now this one.*

**Why can a token only attend to tokens before it?** &nbsp; Click an answer.

<details><summary>A. Earlier tokens are more important</summary>

> ❌ Not quite. Close this and try another one.

</details>

<details><summary>B. To save memory</summary>

> ❌ Not quite. Close this and try another one.

</details>

<details><summary>C. When generating, later tokens do not exist yet, so training must not rely on them</summary>

> ✅ **Yes.** The causal mask makes training match generation. Otherwise the model would learn to cheat by peeking.

</details>

**Your turn:** open [`classroom/exercises/ex05.py`](../../classroom/exercises/ex05.py), press the pencil icon to edit it right on GitHub (in your fork), fill in the function and commit; or run `python classroom/check.py` locally. [How the exercises work.](../../START_HERE.md#the-exercises-three-ways)
<!-- /QUIZ -->

---

### The hand-off

You have now seen every moving part of the forward pass. But we skipped the most important question: **who set those 150 thousand numbers so that a head looks at ` Angeles`?** Nobody did. The carriage now leaves the main line and enters the workshop, where the weights are made.

## [Continue to stage 6: Pretraining &rarr;](../06_pretraining/)
