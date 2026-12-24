<!-- NAV -->
<img src="../../assets/pipeline_01.svg" width="100%" alt="Map of the ten stages. You are at stage 1: input. A carriage carries the data in from the previous stage.">

<p align="center"><a href="../../README.md">&larr; overview</a> &nbsp;&nbsp;&middot;&nbsp;&nbsp; stage 1 of 12 &nbsp;&nbsp;&middot;&nbsp;&nbsp; <a href="../02_tokenizer/"><b>next: tokenizer &rarr;</b></a></p>
<!-- /NAV -->

<!-- DO -->
<p align="center">
<a href="https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/#1"><img src="https://img.shields.io/badge/🧪%20try%20it%20live-in%20your%20browser-FFB238?style=for-the-badge" alt="🧪 try it live: in your browser"></a>
<a href="../../classroom/exercises/ex01.py"><img src="https://img.shields.io/badge/✍️%20build%20it-exercise%2001-6FE3B4?style=for-the-badge" alt="✍️ build it: exercise 01"></a>
<a href="../../notebooks/01_input.ipynb"><img src="https://img.shields.io/badge/📓%20the%20code,%20run-notebook-5CC8FF?style=for-the-badge" alt="📓 the code, run: notebook"></a>
<br><sub>go deeper: <a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/math/03-softmax-and-cross-entropy.md">📐 the math</a> &middot; <a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/angles/01-tokens.md">🔭 other angles</a> &middot; <a href="https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/flashcards.html#the-ten-stages">📇 flashcards</a> &middot; <a href="https://colab.research.google.com/github/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/notebooks/01_input.ipynb">▶ Colab</a></sub>
</p>
<!-- /DO -->

<!-- PREDICT -->
> [!IMPORTANT]
> **🎯 Predict before you read.** Your prompt has 35 characters. How many numbers does the computer store for it: fewer, exactly 35, or more?
>
> Hold your answer in your head. You will check it at the bottom of the page.
<!-- /PREDICT -->

# Stage 1 &middot; Input

> **The question:** when you type a prompt and press Enter, what does the computer actually receive?

<!-- TLDR -->
> [!TIP]
> **In 30 seconds**
>
> | goes in | comes out |
> |---|---|
> | what you type | a row of bytes: whole numbers from 0 to 255 |
>
> **The idea:** a computer can only store numbers, so the first step turns every character into numbers.  
> **Think of it like** spelling a word out loud, one letter at a time, with a code number for each letter.
<!-- /TLDR -->

<img src="../../assets/stage_01.svg" width="100%" alt="Animation: the prompt appears character by character, and under each character its byte value">

## The idea in one breath

A computer has never seen a letter. It stores text as a row of whole numbers between 0 and 255 called **bytes**. `W` is 87. A space is 32. `?` is 63. Our prompt, *What is Los Angeles like in summer?*, is 35 of those numbers and nothing else.

| goes in | comes out |
|---|---|
| keys you pressed | `[87, 104, 97, 116, 32, 105, 115, ...]` &nbsp; 35 bytes |

## Why this is not good enough for a model

- **Too long.** One number per letter means long sequences, and the cost of a transformer grows quickly with length.
- **Too meaningless.** `t` tells you almost nothing. ` weather` tells you a lot.

So the next stage groups bytes into bigger, more meaningful pieces.

## Run it

```bash
python stages/01_input/run.py "What is Los Angeles like in summer?"
```

<!-- RUN:01_input -->
<details open>
<summary><b>Real output</b> from the model saved in this repository</summary>

```text
text       : 'What is Los Angeles like in summer?'
characters : 35
bytes      : 35   (UTF-8: plain English letters are 1 byte each, 'é' is 2, an emoji is 4)

char  byte  binary
 'W'    87  01010111
 'h'   104  01101000
 'a'    97  01100001
 't'   116  01110100
 ' '    32  00100000
 'i'   105  01101001
 's'   115  01110011
 ' '    32  00100000
 'L'    76  01001100
 'o'   111  01101111
 's'   115  01110011
 ' '    32  00100000
 ...

That column of numbers is ALL the model will ever get. Next: group them into tokens.
->  python stages/02_tokenizer/run.py
```

</details>
<!-- /RUN -->

> [!TIP]
> Try a prompt with an accent or an emoji, for example `"café ☀"`. You will see some characters take 2 to 4 bytes. This is why models that work on bytes never meet a character they cannot handle.

<!-- QUIZ -->
## Check yourself

*Your prediction from the top of the page: was it right? Now this one.*

**How many numbers does the computer store for the 35-character prompt about Los Angeles?** &nbsp; Click an answer.

<details><summary>A. One number per word, so 7</summary>

> ❌ Not quite. Close this and try another one.

</details>

<details><summary>B. One byte per character, so 35</summary>

> ✅ **Yes.** Plain English letters are one byte each. Words and meaning do not exist yet at this stage.

</details>

<details><summary>C. It stores the meaning, not numbers</summary>

> ❌ Not quite. Close this and try another one.

</details>

**Your turn:** open [`classroom/exercises/ex01.py`](../../classroom/exercises/ex01.py), press the pencil icon to edit it right on GitHub (in your fork), fill in the function and commit; or run `python classroom/check.py` locally. [How the exercises work.](../../START_HERE.md#the-exercises-three-ways)
<!-- /QUIZ -->

---

### The hand-off

We have **35 bytes**. They are correct but clumsy. The carriage now takes them to the tokenizer, which will pack them into **11 tokens**.

## [Continue to stage 2: Tokenization &rarr;](../02_tokenizer/)
