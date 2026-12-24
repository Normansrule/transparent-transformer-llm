<!-- NAV -->
<img src="../../assets/pipeline_10.svg" width="100%" alt="Map of the ten stages. You are at stage 10: output. A carriage carries the data in from the previous stage.">

<p align="center"><a href="../09_sampling/">&larr; sampling</a> &nbsp;&nbsp;&middot;&nbsp;&nbsp; stage 10 of 12 &nbsp;&nbsp;&middot;&nbsp;&nbsp; <a href="../11_harness/"><b>next: harness &rarr;</b></a></p>
<!-- /NAV -->

<!-- DO -->
<p align="center">
<a href="https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/#10"><img src="https://img.shields.io/badge/🧪%20try%20it%20live-in%20your%20browser-FFB238?style=for-the-badge" alt="🧪 try it live: in your browser"></a>
<a href="../../classroom/exercises/ex10.py"><img src="https://img.shields.io/badge/✍️%20build%20it-exercise%2010-6FE3B4?style=for-the-badge" alt="✍️ build it: exercise 10"></a>
<a href="../../notebooks/10_output.ipynb"><img src="https://img.shields.io/badge/📓%20the%20code,%20run-notebook-5CC8FF?style=for-the-badge" alt="📓 the code, run: notebook"></a>
<br><sub>go deeper: <a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/math/03-softmax-and-cross-entropy.md">📐 the math</a> &middot; <a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/angles/11-sampling.md">🔭 other angles</a> &middot; <a href="https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/flashcards.html#the-ten-stages">📇 flashcards</a> &middot; <a href="https://colab.research.google.com/github/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/notebooks/10_output.ipynb">▶ Colab</a></sub>
</p>
<!-- /DO -->

<!-- PREDICT -->
> [!IMPORTANT]
> **🎯 Predict before you read.** The answer is 18 tokens long. How many times does the whole model run to produce it?
>
> Hold your answer in your head. You will check it at the bottom of the page.
<!-- /PREDICT -->

# Stage 10 &middot; Output

> **The question:** how does one token at a time turn into an answer, and how does it know when to stop?

<!-- TLDR -->
> [!TIP]
> **In 30 seconds**
>
> | goes in | comes out |
> |---|---|
> | one chosen token at a time | the finished answer |
>
> **The idea:** append the token, run the whole model again, and stop at the end token or the length limit.  
> **Think of it like** writing a sentence one word at a time, re-reading it before every word.
<!-- /TLDR -->

<img src="../../assets/stage_10.svg" width="100%" alt="Animation: the answer appears one token chip at a time, each with its id underneath, and is then decoded into the final sentence">

## The idea in one breath

```mermaid
flowchart LR
    P["prompt tokens"] --> M["the whole model<br/>stages 3, 4, 5"]
    M --> S["sample one token<br/>stage 9"]
    S --> Q{"is it<br/>&lt;|end|&gt; ?"}
    Q -- "no: append it to the input" --> M
    Q -- yes --> D["decode ids to text"]
```

This loop is called **autoregressive generation**. It is why chat assistants stream their answers piece by piece: each piece really is computed after the one before it. The model stops because, during alignment, it learned that answers end with the special `<|end|>` token, and eventually it predicts that token like any other.

Decoding is stage 2 in reverse: look up each id's bytes, join them, read the bytes as text.

## Run it

```bash
python stages/10_output/run.py "What is Los Angeles like in summer?"
```

<!-- RUN:10_output -->
<details open>
<summary><b>Real output</b> from the model saved in this repository</summary>

```text
pass  tokens in  chosen              p   text so far
   1         11  ' In'          100.0%   
   2         12  ' summer'      100.0%    In
   3         13  ' Los'         100.0%    In summer
   4         14  ' Angeles'     100.0%    In summer Los
   5         15  ' is'          100.0%    In summer Los Angeles
   6         16  ' usually'     100.0%    In summer Los Angeles is
   7         17  ' hot'         100.0%    In summer Los Angeles is usually
   8         18  ' and'         100.0%    In summer Los Angeles is usually hot
   9         19  ' dry'         100.0%    In summer Los Angeles is usually hot and
  10         20  '.'            100.0%    In summer Los Angeles is usually hot and dry
  11         21  ' People'      100.0%    In summer Los Angeles is usually hot and dry.
  12         22  ' there'       100.0%    In summer Los Angeles is usually hot and dry. People
  13         23  ' often'       100.0%    In summer Los Angeles is usually hot and dry. People there
  14         24  ' go'          100.0%    In summer Los Angeles is usually hot and dry. People there often
  15         25  ' to'          100.0%    In summer Los Angeles is usually hot and dry. People there often go
  16         26  ' the'         100.0%    In summer Los Angeles is usually hot and dry. People there often go to
  17         27  ' beach'       100.0%    In summer Los Angeles is usually hot and dry. People there often go to the
  18         28  '.'            100.0%    In summer Los Angeles is usually hot and dry. People there often go to the beach
  19         29  '<|end|>'      100.0%    In summer Los Angeles is usually hot and dry. People there often go to the beach.

the model chose <|end|>, so generation stops. 18 tokens took 19 forward passes.

decode([393, 380, 598, 559, 262, 329] ...)

   In summer Los Angeles is usually hot and dry. People there often go to the beach.

That is the entire trick. For the whole journey in one go:  python -m transparent_transformer.trace
```

</details>
<!-- /RUN -->

## What the model did not do

It did not check the weather. It has no window and no internet. It produced the most plausible continuation given its training, which is exactly why [stage 8](../08_alignment/) taught it to say so.

Production assistants get live facts through **tool use**: the model writes a structured request such as `get_weather("Los Angeles")`, ordinary software runs it, and the result is pasted into the prompt as more tokens. Then everything you have seen in these ten stages happens again, this time with the facts in view.

## The whole journey in one command

```bash
python -m transparent_transformer.trace "What is the weather in Tokyo?"
```

<!-- QUIZ -->
## Check yourself

*Your prediction from the top of the page: was it right? Now this one.*

**How does the model know when to stop?** &nbsp; Click an answer.

<details><summary>A. It counts words</summary>

> ❌ Not quite. Close this and try another one.

</details>

<details><summary>B. It predicts a special end token, learned during alignment</summary>

> ✅ **Yes.** The end token is a token like any other. Alignment data taught the model that answers finish with it.

</details>

<details><summary>C. The website cuts it off</summary>

> ❌ Not quite. Close this and try another one.

</details>

**Your turn:** open [`classroom/exercises/ex10.py`](../../classroom/exercises/ex10.py), press the pencil icon to edit it right on GitHub (in your fork), fill in the function and commit; or run `python classroom/check.py` locally. [How the exercises work.](../../START_HERE.md#the-exercises-three-ways)
<!-- /QUIZ -->

---

### End of the line

| you now know that... | stage |
|---|---|
| text becomes bytes, bytes become tokens, tokens become ids | [1](../01_input/), [2](../02_tokenizer/) |
| ids become learned vectors | [3](../03_embedding/) |
| a transformer is blocks that add to a stream; attention moves information, the Multi-Layer Perceptron (MLP) stores it | [4](../04_transformer/), [5](../05_attention_closeup/) |
| knowledge comes from next-token prediction, driven by backpropagation | [6](../06_pretraining/), [7](../07_backpropagation/) |
| behaviour comes from alignment | [8](../08_alignment/) |
| the output is a sampled token, repeated | [9](../09_sampling/), [10](./) |

## [Back to the overview &rarr;](../../README.md)
