<p align="center"><a href="01-more-parameters.md">&larr; More parameters</a> &nbsp;&middot;&nbsp; <a href="README.md">advanced track</a> &nbsp;&middot;&nbsp; <a href="03-kv-cache.md"><b>The KV cache &rarr;</b></a></p>

# Advanced 2 · The modern block

> **The question:** GPT-2 came out in 2019. What did newer open chat models (LLaMA, Mistral, Qwen and others) change inside the block?

> [!TIP]
> **In 30 seconds**
>
> | goes in | comes out |
> |---|---|
> | the GPT-2 block from stage 4 | the LLaMA-style block, built and tested one change at a time |
>
> **The idea:** the skeleton stays the same: norm, attention, add; norm, MLP, add. Four parts are swapped for better ones.
> **Think of it like** the same car body with a new engine, gearbox and tyres. It drives the same roads, a bit better.

## The four swaps

| part | GPT-2 | modern | why |
|---|---|---|---|
| **normalise** | LayerNorm: subtract the mean, divide by the spread | **RMSNorm**: only divide by the size (root mean square) | simpler and faster; the mean turned out not to matter |
| **position** | add a learned vector for each position | **RoPE**: turn each query and key by an angle that grows with position | attention then depends on the *distance* between tokens |
| **MLP** | up → GELU → down (2 matrices) | **SwiGLU**: a second branch acts as a gate (3 matrices) | the gate decides how much of each number gets through |
| **attention** | each head has its own key and value | **grouped-query attention (GQA)**: several heads share one key and value | less memory while chatting ([advanced 3](03-kv-cache.md)) |

Two small changes as well: **no biases** in the layers, and, in big models, a **separate output table**.

### RoPE in one picture

Draw a pair of numbers from a query as an arrow. RoPE turns the arrow by *position × speed*. It does the same to a key. The attention score depends only on the angle *between* the two arrows. That angle depends only on how far apart the tokens are. So moving both tokens along the text does not change the score. A test checks this. In the [advanced lab](https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/advanced.html#modern) you can turn the arrows yourself.

```text
query at position m: turn by m × speed      key at position n: turn by n × speed
the score depends only on (m − n) × speed
```

Each pair of numbers turns at its own speed, from fast to very slow. Like the hands of a clock, together they tell near from far.

### SwiGLU in one line

```text
GPT-2 MLP:  down( GELU( x · W_up ) )
SwiGLU:     down( SiLU( x · W_gate ) × ( x · W_up ) )        SiLU(a) = a × sigmoid(a)
```

One branch makes values. The other decides, for each value, how much to let through. It has three matrices instead of two, so each is made a bit narrower to keep the same size.

## Built by hand, checked by tests

[`modern.py`](../transparent_transformer/modern.py) builds every part with its backward pass written out:

- **RMSNorm:** the LayerNorm formula without the mean term.
- **RoPE:** the backward pass turns the arrow back the other way.
- **SwiGLU:** the product rule, applied to the two branches.
- **GQA:** a shared key or value adds up the gradients from every head that used it.

`tests/test_modern.py` checks all of them against numerical gradients. With the GPT-2 settings, the class gives exactly the same outputs as our GPT. So every difference below comes from the part that was swapped.

## Measured: GPT-2 to LLaMA style, one change at a time

<!-- MODERN_TABLE -->
**Eight novels** (much more to learn):

| design | parameters | held-out loss, each run | average |
|---|--:|:-:|--:|
| GPT-2 block (stages 1-10) | 153,344 | 3.528, 3.524 | **3.526** |
| + RMSNorm | 153,282 | 3.538, 3.526 | **3.532** |
| + no biases | 153,408 | 3.557, 3.541 | **3.549** |
| + RoPE | 153,408 | 3.392, 3.386 | **3.389** |
| + SwiGLU | 153,280 | 3.339, 3.325 | **3.332** |
| + GQA, 2 K/V groups (LLaMA-style) | 153,152 | 3.345, 3.330 | **3.338** |

**Weather text** (little to learn):

| design | parameters | held-out loss, each run | average |
|---|--:|:-:|--:|
| GPT-2 block (stages 1-10) | 153,344 | 0.348, 0.356 | **0.352** |
| + RMSNorm | 153,282 | 0.357, 0.353 | **0.355** |
| + no biases | 153,408 | 0.365, 0.355 | **0.360** |
| + RoPE | 153,408 | 0.361, 0.353 | **0.357** |
| + SwiGLU | 153,280 | 0.349, 0.347 | **0.348** |
| + GQA, 2 K/V groups (LLaMA-style) | 153,152 | 0.344, 0.348 | **0.346** |
<!-- /MODERN_TABLE -->

Each row keeps the changes above it and adds one more. Every design has the same size (153,344 parameters, ± 0.2%). We trained each twice, from different random starts. On the novels the two runs agree within 0.016, so the gaps are real.

- **RoPE is the big one: 3.549 → 3.389.** Knowing *how far back* a word is helps more than knowing its exact slot.
- **SwiGLU helps too: → 3.332.**
- **RMSNorm and dropping biases cost a little here** (3.526 → 3.549). Their real gain is speed at large scale, which this test cannot show.
- **GQA is free: 3.332 → 3.338.** That change is smaller than the noise, and it halves the memory needed while chatting. That is why big models use it.
- **Overall: 3.526 → 3.338 at the same size.** That beats making the GPT-2 model 2.7 times bigger ([advanced 1](01-more-parameters.md): 3.368). On the weather text all designs are close (0.352 → 0.346): there is little left to learn.

The papers that introduced these parts found the same pattern at much larger scale: RoPE (Su et al., 2021) and SwiGLU (Shazeer, 2020) improve quality; RMSNorm (Zhang and Sennrich, 2019) and GQA (Ainslie et al., 2023) keep quality while costing less.

## Run it

```bash
python -m transparent_transformer.modern      # 6 designs x 2 runs, about an hour on a laptop
```

## Check yourself

<details><summary><b>LLaMA 3 70B has 64 query heads and 8 key/value heads. By how much does that shrink the KV cache, compared with 64 of each?</b></summary>

> By 8 times: the cache stores only the 8 shared keys and values per token and layer. At 8,192 tokens in 16-bit: 2.5 GiB per conversation instead of 20 GiB ([advanced 3](03-kv-cache.md)).

</details>
