<p align="center"><a href="03-kv-cache.md">&larr; The KV cache</a> &nbsp;&middot;&nbsp; <a href="README.md">advanced track</a> &nbsp;&middot;&nbsp; <a href="05-from-this-model-to-chatgpt.md"><b>To ChatGPT &rarr;</b></a></p>

# Advanced 4 · Speculative decoding

> **The question:** a big model writes one token at a time. Can a small model do some of the writing, without changing a single word?

> [!TIP]
> **In 30 seconds**
>
> | goes in | comes out |
> |---|---|
> | a prompt, a small draft model and a big target model | exactly the big model's text, with about a quarter of the big model's passes |
>
> **The idea:** a small "draft" model guesses the next few tokens. The big "target" model checks all of them in one pass. We keep the guesses up to the first wrong one. There, we take the target's own token.
> **Think of it like** a junior writer and an editor. The junior drafts a sentence. The editor approves it word by word, and rewrites from the first word they would have chosen differently.

## Why checking is cheaper than writing

Writing goes in order: token 5 cannot be chosen before token 4. Checking does not: one pass over *prompt + 4 guesses* gives the target's choice at every position at once. (Training uses the same trick.) So checking four guesses costs one pass of the big model, not four.

```text
prompt: "In winter Chicago"                                  (real rounds, from the measurement below)
round 1  draft guesses   is · about · 5 · 5                    4 cheap passes of the small model
         target checks   is ✓  about ✗                         1 pass of the big model
         kept: "is", then the target's own word: "cold"
round 2  draft guesses   and · clear · . · ⏎
         target checks   and ✓  clear ✗
         kept: "and", then the target's own word: "windy"       -> "In winter Chicago is cold and windy"
```

When all four guesses are right, the same pass also gives the target's next token for free: five tokens for one pass.

The result is exactly the text the target would write alone. Every kept token is one the target would have chosen. At the first disagreement, the target's choice wins. There is also a version for sampling (Leviathan et al., 2023; Chen et al., 2023); see below.

## Measured

Four guesses per round, 40 new tokens, six prompts, and two pairs of models from the [scaling study](01-more-parameters.md):

| draft → target | same text as the target alone | target passes for 40 tokens | guesses accepted | time, target alone → with draft |
|---|:-:|:-:|:-:|:-:|
| nano (39,392) → lesson (153,344) | **6 of 6** | **10.2** (3.9 tokens per pass) | 183 of 232 (79%) | 108 → 86 ms (1.3× faster) |
| lesson (153,344) → medium (899,840) | **6 of 6** | **9.7** (4.1 tokens per pass) | 187 of 227 (82%) | 364 → 217 ms (1.7× faster) |

Both models in a pair learned the same text, so the small one usually guesses right. The bigger the target compared with the draft, the more time we save: 1.3 times faster when the target is 4 times bigger, 1.7 times when it is 6 times bigger. Timings vary by about 20% between runs; pass counts do not.

Why is the time saved smaller than the passes saved? On a laptop processor the draft is not free, and checking 5 tokens costs more than checking 1. On a graphics card, checking 5 tokens costs about the same as checking 1, because the slow part is loading the weights. So there the savings are much closer to the pass count.

The [advanced lab](https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/advanced.html#spec) runs both models in your browser. Green guesses were kept, red ones rejected, and blue is the target's own token. A test checks that the browser gets exactly what Python gets.

## With sampling, not just greedy

Chat models usually *sample* (stage 9): they roll weighted dice. Speculative decoding still works, with one change:

1. The draft rolls its own dice and picks a guess x. Its chance of picking x is q(x).
2. The target keeps the guess with chance **min(1, p(x) / q(x))**, where p(x) is the target's own chance for x.
3. At the first rejected guess, the target rolls again, using only the leftover chances **max(0, p − q)**.

Tokens the draft picks too often get thinned out. Tokens it picks too rarely get topped up. In the end, every token comes out with **exactly** the target's own chances.

[`speculative_sample()`](../transparent_transformer/inference.py) does this. A test runs it 1,000 times. The first token's counts match the target's chances closely, and not the draft's. The 3-token endings look as much like the target's own as two batches of the target's own samples do. Cost: about 10 passes of the target per 40 tokens, the same as without sampling.

## Run it

```bash
python -m transparent_transformer.inference
```

Code: `speculative()` in [`inference.py`](../transparent_transformer/inference.py), 25 lines.

## Check yourself

<details><summary><b>The draft is wrong on every guess. Is the output still correct? Is it slower than the target alone?</b></summary>

> Still exactly correct: each round keeps zero guesses and adds the target's own token, so it degrades to ordinary generation (one target pass per token), plus the wasted draft work. Speed depends on how often the draft agrees.

</details>
