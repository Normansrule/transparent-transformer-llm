<p align="center"><a href="02-the-modern-block.md">&larr; The modern block</a> &nbsp;&middot;&nbsp; <a href="README.md">advanced track</a> &nbsp;&middot;&nbsp; <a href="04-speculative-decoding.md"><b>Speculative decoding &rarr;</b></a></p>

# Advanced 3 · The KV cache

> **The question:** stage 10 runs the whole text through the model again for every new token. Is all that work needed?

> [!TIP]
> **In 30 seconds**
>
> | goes in | comes out |
> |---|---|
> | a prompt, then one new token at a time | exactly the same tokens, for a fraction of the work |
>
> **The idea:** earlier tokens never change, so their keys and values never change either. Keep them in a cache. Then each new token needs one row of work, not a full re-run. The price is memory.
> **Think of it like** a running total. You add the newest number. You do not re-add the whole column each time.

## Why it works

A token can only look *back* (the mask from [stage 5](../stages/05_attention_closeup/)). So when token 51 arrives, tokens 1 to 50 have the same keys and values as one step ago. Without a cache, the model works them all out again anyway.

```text
without a cache   step 1: [The climate of Oslo]          4 tokens through every layer
                  step 2: [The climate of Oslo is]       5
                  step 3: [The climate of Oslo is cold]  6      ... total grows like n² / 2

with a cache      prefill: [The climate of Oslo]         4 tokens, keys and values kept
                  step 2:                      [is]      1 token, attends to the stored keys and values
                  step 3:                    [cold]      1      ... total grows like n
```

Writing now has two phases. **Prefill** reads the whole prompt at once. **Decode** then adds one token at a time. Chat services time them separately: "time to first token" is prefill, and "tokens per second" is decode.

## Measured on the lesson model

[`inference.py`](../transparent_transformer/inference.py) builds the cache in about 25 lines. We compare it with stage 10's loop, writing 50 new tokens:

| prompt | same tokens? | tokens pushed through the model |
|---|:-:|:-:|
| *The climate of Oslo* | yes | 1,425 → 53 |
| *In winter Chicago* | yes | 1,425 → 53 |
| *People in Tokyo often* | yes | 1,475 → 54 |

Every token is the same (a test checks this too). On the build machine it took 139 to 167 ms without the cache and 18 to 22 ms with it: **7 to 8 times faster**. Timings vary by about 20% between runs; the token counts do not. The longer the text, the bigger the saving.

## The cache in the modern block

[`decode_step_modern()`](../transparent_transformer/inference.py) does the same for the LLaMA-style block of [advanced 2](02-the-modern-block.md). Two details, as in real servers:

- **Keys are stored after RoPE has turned them.** A key's angle depends only on its own position, which never changes. So old keys never need turning again.
- **Only the shared groups are stored.** With grouped-query attention, 4 heads share 2 key/value groups. So the cache holds 2 sets, not 4.

On the LLaMA-style lesson model, writing 50 tokens: the same tokens as the plain loop, and a cache of **27,648 bytes with 2 groups against 55,296 with 4**. Exactly half. A test checks both.

## The price: memory

For every layer and every token so far, the cache holds one key and one value per key/value head:

```text
cache bytes = 2 (K and V) × layers × K/V heads × head width × tokens × bytes per number
```

| model (published architecture) | context | cache, one conversation, 16-bit |
|---|:-:|:-:|
| GPT-2 small | 1,024 | 36 MiB |
| LLaMA 2 7B | 4,096 | 2,048 MiB |
| LLaMA 3 8B | 8,192 | 1,024 MiB (4,096 without grouped-query attention) |
| LLaMA 3 70B | 8,192 | 2,560 MiB (20,480 without grouped-query attention) |

Now multiply by the number of users at once. Often the cache, not the model itself, decides how many chats fit on one graphics card. That is why newer models share keys and values ([grouped-query attention](02-the-modern-block.md)). It is also why long chats are expensive. Try the memory slider in the [advanced lab](https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/advanced.html#kv).

## Run it

```bash
python -m transparent_transformer.inference
```

## Check yourself

<details><summary><b>Why can a model with learned position vectors (like this one) only use the cache inside one 64-token window?</b></summary>

> When the window slides, every token's position number changes, so its stored keys and values (which include the position vector) are no longer valid. Models with rotary positions (RoPE) and much longer windows avoid sliding in normal use.

</details>
