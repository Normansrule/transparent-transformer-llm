<!-- NAV -->
<img src="../../assets/pipeline_09.svg" width="100%" alt="Map of the ten stages. You are at stage 9: sampling. A carriage carries the data in from the previous stage.">

<p align="center"><a href="../08_alignment/">&larr; alignment</a> &nbsp;&nbsp;&middot;&nbsp;&nbsp; stage 9 of 12 &nbsp;&nbsp;&middot;&nbsp;&nbsp; <a href="../10_output/"><b>next: output &rarr;</b></a></p>
<!-- /NAV -->

<!-- DO -->
<p align="center">
<a href="https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/#9"><img src="https://img.shields.io/badge/🧪%20try%20it%20live-in%20your%20browser-FFB238?style=for-the-badge" alt="🧪 try it live: in your browser"></a>
<a href="../../classroom/exercises/ex09.py"><img src="https://img.shields.io/badge/✍️%20build%20it-exercise%2009-6FE3B4?style=for-the-badge" alt="✍️ build it: exercise 09"></a>
<a href="../../notebooks/09_sampling.ipynb"><img src="https://img.shields.io/badge/📓%20the%20code,%20run-notebook-5CC8FF?style=for-the-badge" alt="📓 the code, run: notebook"></a>
<br><sub>go deeper: <a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/math/03-softmax-and-cross-entropy.md">📐 the math</a> &middot; <a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/angles/04-softmax-and-temperature.md">🔭 other angles</a> &middot; <a href="https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/3d.html#simplex">🧊 in 3D</a> &middot; <a href="https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/flashcards.html#the-ten-stages">📇 flashcards</a> &middot; <a href="https://colab.research.google.com/github/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/notebooks/09_sampling.ipynb">▶ Colab</a></sub>
</p>
<!-- /DO -->

<!-- PREDICT -->
> [!IMPORTANT]
> **🎯 Predict before you read.** If you ask the same question twice, do you get the same answer? What would make it different?
>
> Hold your answer in your head. You will check it at the bottom of the page.
<!-- /PREDICT -->

# Stage 9 &middot; Sampling

> **The question:** the transformer produced 768 scores. How does that become one word?

<!-- TLDR -->
> [!TIP]
> **In 30 seconds**
>
> | goes in | comes out |
> |---|---|
> | 768 scores | one chosen token |
>
> **The idea:** turn the scores into probabilities, then choose: always the top one (greedy), a weighted dice roll (temperature), or a short search over several paths (beam search).  
> **Think of it like** picking from a menu ranked by how much you would enjoy each dish.
<!-- /TLDR -->

<img src="../../assets/stage_09.svg" width="100%" alt="Animation: bar charts of the real top five candidate tokens at several steps of the answer, with the chosen one highlighted in green">

## The idea in one breath

A language model never outputs a word. It outputs a **probability for every token in its vocabulary**. A separate, very small piece of code then rolls a weighted die. That is sampling, and it is the only place randomness enters.

```mermaid
flowchart LR
    L["logits<br/>(768 scores)"] --> T["divide by<br/>temperature"]
    T --> K["top-k: keep the<br/>k best"]
    K --> P["top-p: keep the smallest set<br/>adding up to p"]
    P --> S["softmax:<br/>scores to probabilities"]
    S --> D["roll the<br/>weighted die"]
    D --> TOK["one token id"]
```

| knob | low value | high value |
|---|---|---|
| **temperature** | safe, repetitive; at 0 always the top choice ("greedy") | surprising, creative, more mistakes |
| **top-k** | only a few candidates survive | the long tail is allowed in |
| **top-p** | only the confident core survives | nearly everything is allowed |

## Why the same question can give different answers

The weights did not change. The die roll did. The demo below uses the Supervised Fine-Tuning (SFT) checkpoint because it is genuinely undecided between two answer styles, so you can watch temperature decide which one you get.

## Beam search: keep several answers alive

Greedy decoding picks the single best token at each step. That is short-sighted: a slightly worse first token can open the way to a much more likely sentence. **Beam search** keeps the *k* most likely partial answers (the beam), extends each by its *k* best next tokens, and keeps the best *k* of the results. It is the search idea of AIMA chapters 3–4 (best-first search with a bounded frontier: *local beam search*) applied to the tree of all possible continuations; Ekman's *Learning Deep Learning* uses it for text autocompletion (chapter 11).

```text
score(answer) = log p(token 1) + log p(token 2 | token 1) + ...      the log-probability of the whole answer
greedy:  1 answer kept per step        beam (width k):  k answers kept per step        exhaustive: 768^n answers
```

Two things to look for in the output below:

1. On the **base model**, which hesitates, beam search can find a continuation the model rates as far more likely: after *In winter Chicago*, greedy drifts into a weather report for Miami (log p −4.33) while the beam stays on Chicago (−2.22). Where greedy is already best, the beam returns the same text. It can even do worse, because the greedy path can be pruned from the beam: a better heuristic, not a guarantee.
2. On the **fine-tuned model**, which is sure of nearly every token, beam search gives the same answers as greedy. Searching only helps where there is doubt.

Most chat assistants sample instead of searching: the most likely answer is often the dullest one. Translation and speech recognition, where one answer is right, use beam search. Code: `beam_search()` in [`sampling.py`](../../transparent_transformer/sampling.py).

## Run it

```bash
python stages/09_sampling/run.py
```

<!-- RUN:09_sampling -->
<details open>
<summary><b>Real output</b> from the model saved in this repository</summary>

```text
the SAME logits, reshaped by temperature. Probability of the top 4 candidates:

   temperature           ' R'        ' I'      ' the'        ' S'
   0.2                  95.2%        4.8%        0.0%        0.0%
   0.7                  70.1%       29.9%        0.0%        0.0%
   1.0                  64.4%       35.5%        0.0%        0.0%
   1.5                  57.9%       38.9%        0.2%        0.1%
   3.0                  16.6%       13.6%        1.0%        0.8%

   low temperature -> the favourite wins almost always.  high -> the underdogs get a chance.

temperature 0.0: five answers to 'What is the weather in Seattle?'
   Right now it is 55 degrees and cloudy in Seattle.
   Right now it is 55 degrees and cloudy in Seattle.
   Right now it is 55 degrees and cloudy in Seattle.
   Right now it is 55 degrees and cloudy in Seattle.
   Right now it is 55 degrees and cloudy in Seattle.

temperature 0.8: five answers to 'What is the weather in Seattle?'
   Right now it is 55 degrees and cloudy in Seattle.
   Right now it is 55 degrees and cloudy in Seattle.
   I cannot see live weather data, but Seattle is usually cloudy and rainy.
   I cannot see live weather data, but Seattle is usually cloudy and rainy.
   Right now it is 55 degrees and cloudy in Seattle.

temperature 2.5: five answers to 'What is the weather in Seattle?'
   Ri� Singapore and rainy winter to drop climate  4+ thend li about in 5, aions Y Yall 70 now it is very of� inind.
   Rrom�Cities is usuallyonoluluow What, Boston veryre hills.
   I cannot see usually cloudy and IN usually cloudy.� in Denver is cloudyrom visit San n cold andideings chan.
   ��erlin sunny.
   um I cannot� t P Reykjavik.

BEAM SEARCH (width 4) vs GREEDY, the base model continuing text for 16 tokens. log p = how likely the whole
continuation is under the model (closer to 0 is more likely):

   'The climate of Oslo'
      greedy  log p   -0.06  ' is cold and clear. Summer in Oslo is mild and clear. Winter in Oslo'
      beam    log p   -0.06  ' is cold and clear. Summer in Oslo is mild and clear. Winter in Oslo'
   'In winter Chicago'
      greedy  log p   -4.33  ' is cold and windy.\nWeather report for Miami: hot and humid, with'
      beam    log p   -2.22  ' is cold and windy. People in Chicago often walk by the lake.'
   'People in Tokyo often'
      greedy  log p   -3.26  ' watch the cherry trees.\nThe climate of Oslo is'
      beam    log p   -3.26  ' watch the cherry trees.\nThe climate of Oslo is'

the fine-tuned model, 12 questions: beam search gives the same answer as greedy for 12 of 12.
A model that is sure of every token leaves nothing to search; beam search matters where the model hesitates.

->  python stages/10_output/run.py
```

</details>
<!-- /RUN -->

## Read the code

[`transparent_transformer/sampling.py`](../../transparent_transformer/sampling.py): `sample_next()` is the die, `generate()` is the loop around it.

<!-- QUIZ -->
## Check yourself

*Your prediction from the top of the page: was it right? Now this one.*

**With temperature set to 0, asking the same question twice gives...** &nbsp; Click an answer.

<details><summary>A. The same answer: it always takes the top token</summary>

> ✅ **Yes.** Randomness only enters at the sampling step. Temperature 0 removes it. Try it with the slider above.

</details>

<details><summary>B. A different answer each time</summary>

> ❌ Not quite. Close this and try another one.

</details>

<details><summary>C. An error</summary>

> ❌ Not quite. Close this and try another one.

</details>

**Your turn:** open [`classroom/exercises/ex09.py`](../../classroom/exercises/ex09.py), press the pencil icon to edit it right on GitHub (in your fork), fill in the function and commit; or run `python classroom/check.py` locally. [How the exercises work.](../../START_HERE.md#the-exercises-three-ways)
<!-- /QUIZ -->

---

### The hand-off

We have **one** token. The answer needs about fifteen. So the token is glued onto the end of the input and the *entire* model, stages 3 to 5, runs again. And again.

## [Continue to stage 10: Output &rarr;](../10_output/)
