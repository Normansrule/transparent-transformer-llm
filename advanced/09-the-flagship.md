<p align="center"><a href="08-other-model-families.md">&larr; Other model families</a> &nbsp;&middot;&nbsp; <a href="README.md">advanced track</a> &nbsp;&middot;&nbsp; <a href="README.md"><b>back to the track &rarr;</b></a></p>

# Advanced 9 · The flagship: a bigger, hybrid model

> **The question:** take everything the track measured, and build the best model this repository can train. How good is it, and can you run it yourself?

> [!TIP]
> **In 30 seconds**
>
> | goes in | comes out |
> |---|---|
> | the lessons of chapters 1 to 8 | a 4.7-million-parameter model that mixes attention and recurrence, trained on the novels, running in your browser |
>
> **The idea:** chapter 8 found that recurrence predicts the novels best and needs little memory, but only attention can copy exactly. So use both: stack some blocks of each kind. This is what Jamba and NVIDIA's Nemotron-H do at billions of parameters.
> **Think of it like** a reader with a notebook and a bookmark. The notebook (recurrence) holds the gist of everything so far. The bookmark (attention) lets them flip back a few pages to check an exact word.

## Step 1: which hybrid?

Before spending an hour of training on a big model, test the idea small. Each design has the lesson model's 153 thousand parameters and two blocks. A hybrid gets one block of each kind. The order matters, so both orders are tested.

<!-- STUDY_TABLE -->
| design | blocks | parameters | held-out loss, each run | average | copy 8 tokens | copy 32 tokens | tokens 128–255, full attention | with a 64-token window |
|---|:-:|--:|:-:|--:|:-:|:-:|:-:|:-:|
| attention only (advanced 2) | `aa` | 153,152 | 3.345, 3.330 | **3.338** | 100% | 100% | 4.728 | 3.355 |
| recurrence only (advanced 8) | `rr` | 153,408 | 3.254, 3.250 | **3.252** | 12% | 3% | 3.267 | 3.267 |
| recurrence, then attention | `ra` | 153,472 | 3.285, 3.283 | **3.284** | 100% | 100% | 3.828 | 3.303 |
| attention, then recurrence | `ar` | 153,472 | 3.309, 3.303 | **3.306** | 100% | 100% | 3.628 | 3.330 |

Blocks: `a` = attention, `r` = recurrence, from the bottom up. Same novels and training as advanced 8. Copy: share of 32-symbol random tokens repeated exactly (guessing gets 3%). Last two columns: average loss at positions 128–255 when reading 256 tokens after training on 64, with attention over everything or over the last 64 tokens only (recurrence only has no attention to limit).
<!-- /STUDY_TABLE -->

- **Both hybrids copy perfectly.** One attention block is enough to repeat 32 random tokens exactly. Recurrence alone could not do it at all.
- **They also predict the novels better than attention alone:** 3.284 for recurrence first, against 3.338. Pure recurrence is still a little better on the novels (3.252), but it cannot copy.
- **Order matters a little.** Recurrence first wins (3.284 against 3.306), in both runs. One guess at why: the recurrence block first folds a summary of the text so far into every token, so the attention block above has richer keys to look up.
- **A sliding window lets every design read 256 tokens.** Full attention fails again past position 64, as in [advanced 7](07-long-context.md): 4.73 for attention alone, 3.83 for the hybrid. Limiting attention to the last 64 tokens fixes both (3.36 and 3.30), because every distance it then sees was seen in training. The hybrid keeps its lead. But at this size it gains no more from the far past than attention alone does.

So the flagship puts recurrence first, and its attention uses a 64-token sliding window when writing long texts.

## Step 2: the flagship

The flagship uses the winning order and grows it. It has six blocks of width 256: recurrence, recurrence, attention, recurrence, recurrence, attention. That is one attention block in every three. Attention has 8 heads that share 2 key-value groups (grouped-query attention, [advanced 2](02-the-modern-block.md)).

Where its 4,724,480 parameters go:

| part | parameters | share |
|---|--:|--:|
| token table (768 tokens × 256, shared with the output) | 196,608 | 4% |
| 2 attention blocks (queries and outputs 256 × 256; keys and values 256 × 64) | 327,680 | 7% |
| 4 recurrence blocks (four 256 × 256 matrices each) | 1,049,600 | 22% |
| 6 SwiGLU MLPs (256 → 683 → 256) | 3,147,264 | 67% |
| norms | 3,328 | 0.1% |

You can rebuild this count in the [parameters explorer](https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/parameters.html) (preset "our flagship"). It is 1.7 times the largest model of [advanced 1](01-more-parameters.md).

To know whether the hybrid design helps, it needs a fair rival. The rival has the same size, the same data and the same 3,000 training steps, but attention in all six blocks. Both also face a prediction. In advanced 1, six GPT-2-style models from 39 thousand to 2.8 million parameters trained with this same budget. A curve through them fits all six within 0.005:

> held-out loss = E + A / N<sup>α</sup>, with N the number of parameters

This is the shape of the *scaling laws* found for large models (Kaplan et al., 2020; Hoffmann et al., 2022). E is a floor: the loss that no number of parameters can beat with this much training. The curve tells us what a GPT-2-style model of the flagship's size *should* reach.

<!-- FLAGSHIP_TABLE -->
| model | blocks | parameters | held-out loss | memory while writing token 1,000 |
|---|:-:|--:|--:|--:|
| GPT-2 style, the largest of advanced 1 | 6 attention | 2,829,312 | 3.186 | 4.61 MB, but it cannot read past 64 |
| rival: attention in every block | 6 attention, 0 recurrence | 4,726,528 | 3.087 | 1.54 MB |
| **flagship: hybrid** | 2 attention, 4 recurrence | 4,724,480 | 2.894 | 0.51 MB |
| GPT-2 style at 4.7 million, predicted by the line | 6 attention | 4,724,480 | 3.166 | – |

All trained on the novels for the same 3,000 steps of 16 × 64 tokens. The line through advanced 1's six sizes: loss = 3.08 + 189 / N^0.50, where N is the number of parameters.
<!-- /FLAGSHIP_TABLE -->

- **The hybrid wins clearly: 2.894 against 3.087** for the all-attention rival of the same size. That gap (0.19) is twice what advanced 1 gained by growing from 900 thousand to 2.8 million parameters (0.09). The hybrid led at every checkpoint: 3.48 against 3.91 at step 500, 3.00 against 3.22 at step 2,000.
- **Both beat the line.** It predicts 3.166 for a GPT-2-style model this size. The rival, with its modern attention blocks, lands at 3.087, right on the line's floor (3.084). The hybrid goes 0.19 *below* the floor. No GPT-2-style model of any size gets there with this much training: the design is worth more than any number of extra parameters.
- **It is also the cheapest to run.** At token 1,000 it carries 0.51 MB, a third of the rival's 1.54 MB. With the sliding window below, it carries 35 KB at any length.
- **Training cost about the same:** 50 minutes for the hybrid and 56 for the rival, each on one CPU (central processing unit) core.

## Three times longer

The flagship was still improving at step 3,000. So both flagships trained again, from the start, for 9,000 steps: about five passes over the novels.

<!-- LONGER9_TABLE -->
| model | step 3,000 | step 6,000 | best in 9,000 steps |
|---|:-:|:-:|:-:|
| rival: attention in every block | 3.213 | 2.997 | **2.907** |
| flagship: hybrid | 3.000 | 2.859 | **2.832** |

The learning rate is planned over 9,000 steps here, so step 3,000 is not the same as the 3,000-step runs above.
<!-- /LONGER9_TABLE -->

- **The hybrid's lead holds, but shrinks:** 2.832 against 2.907. That is 0.08, down from 0.19 after 3,000 steps. Both improved, but the rival gained more.
- **The novels run out.** The hybrid's held-out loss stopped improving around step 7,000, while its training loss kept falling. The gap between the two grew from 0.02 at step 1,750 to 0.42 at step 9,000: it is starting to memorise the books. The rival's gap is 0.13. This is [advanced 1](01-more-parameters.md)'s lesson again: more parameters and more passes need more text.
- **Its best weights come from step 8,250.** After that, more passes over the same eight books no longer helped.

## Seven times more text: the library

So give it more text. `data/get_library.py` downloads 26 more public-domain novels, from *Pride and Prejudice* to *War and Peace* (27.7 MB, each checked by fingerprint). Books already among the eight are left out, so no held-out paragraph can sneak into training. Both flagships trained again for 9,000 steps, on the eight novels plus the library: 12.7 million tokens instead of 1.8 million. They are tested on exactly the same held-out paragraphs of the eight novels as before.

<!-- LIBRARY_TABLE -->
| model | trained on | training tokens | held-out loss (the novels) | loss on its own training text | gap | held-out loss (the 26 new books) |
|---|---|--:|--:|--:|--:|--:|
| rival: attention in every block | the 8 novels | 1.8 million | 2.907 | 2.779 | +0.127 | 3.252 |
| rival: attention in every block | the library: 8 + 26 novels | 12.7 million | **2.959** | 2.938 | +0.022 | 2.819 |
| flagship: hybrid | the 8 novels | 1.8 million | 2.832 | 2.445 | +0.387 | 3.245 |
| flagship: hybrid | the library: 8 + 26 novels | 12.7 million | **2.844** | 2.811 | +0.033 | 2.700 |

All 9,000 steps of 16 × 64 tokens, the same tokenizer and the same held-out paragraphs of the eight novels. Gap = held-out minus training loss at the kept weights: how much the model memorised.
<!-- /LIBRARY_TABLE -->

- **The memorising stops.** On the novels alone, the hybrid's gap between training and held-out loss reached 0.39. With the library it is 0.03. It sees each paragraph less than once, so it cannot learn any by heart.
- **It reads new books far better:** 2.70 on held-out paragraphs of the 26 new books, against 3.25 for the model that only read the eight novels.
- **On the eight novels themselves, it is about even** (2.844 against 2.832). They are now only 14% of what it reads. But it was still improving at the last step, while the novels-only run had stalled since step 7,000.
- **The hybrid's lead grows back:** 0.12 over its rival (2.844 against 2.959), up from 0.08 on the novels alone. And 0.12 on the new books too (2.700 against 2.819).

So the lab now runs the library flagship. Real models are trained the same way: on far more text than they can memorise, seen about once.

### Training on: a warm restart

The library flagship was still improving at step 9,000. So both models trained 9,000 steps more, starting from their best weights. The learning rate climbs again (to half its first peak) and glides down a second time: a *warm restart* (Loshchilov and Hutter, 2017). The first few hundred steps undo a little of the polish, then the slow descent goes further than before.

<!-- CONT_TABLE -->
| model | after 9,000 steps | best in steps 9,000–18,000 | at step | loss on its own training text | held-out loss (the 26 new books) |
|---|:-:|:-:|--:|--:|--:|
| rival: attention in every block | 2.959 | **2.866** | 18,000 | 2.835 | 2.723 |
| flagship: hybrid | 2.844 | **2.770** | 18,000 | 2.707 | 2.623 |

Held-out loss on the novels unless marked. The second 9,000 steps start from the best weights of the first, with a new learning-rate cycle at half the peak.
<!-- /CONT_TABLE -->

- **Worse first, then better.** The new climb in learning rate shakes the weights: the hybrid's held-out loss rises from 2.844 to 2.931 in the first 500 steps. It is back below where it started by step 14,000, then keeps going down.
- **Both models improve by 0.07–0.10.** The hybrid reaches 2.770 on the novels and 2.623 on the 26 new books; the rival 2.866 and 2.723. The hybrid now beats even the run that trained only on the eight novels (2.832), and still leads its rival by 0.10.
- **Still no memorising:** the gap between training and held-out loss stays small (0.06 for the hybrid). It has now seen the library about one and a half times.
- **Still improving at the last step** (0.01 in the last 1,000 steps), but slowly. More steps would help less each time; a larger model or more text would help more.

The lab now runs this 18,000-step flagship.

## Reading long texts: a sliding window

[Advanced 7](07-long-context.md) showed the problem: past its training length, attention meets distances it has never seen. Both flagships trained on 64-token pieces. Here they read 256 tokens of held-out text:

<!-- FLAG_LONG -->
| model | attention reads | positions 0–63 (trained) | 64–127 | 128–255 |
|---|---|:-:|:-:|:-:|
| rival: attention in every block | everything | 3.058 | 3.271 | 3.910 |
| rival: attention in every block | the last 64 tokens | 3.058 | 3.010 | 3.102 |
| flagship: hybrid | everything | 2.876 | 2.786 | 2.914 |
| flagship: hybrid | the last 64 tokens | 2.876 | 2.784 | 2.899 |

Average held-out loss over each band of positions; lower is better.
<!-- /FLAG_LONG -->

- **The rival falls apart past its window** (3.91 at the far end), like every attention-only model in this track. The sliding window fixes it (3.10): every distance it then sees is between 0 and 63.
- **The hybrid barely notices, even with full attention** (2.91 at the far end). Four of its six blocks are recurrence, which never cared about position. With the window it reads 2.90.
- **With the window, both read any length with a fixed memory.** That is how the browser version below writes hundreds of tokens.

## Run it in your browser

The [advanced lab](https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/advanced.html#flagship) runs the flagship on your own device. Nothing is sent anywhere. Four tricks make it fit and run fast:

- **Fewer bits per weight.** Each weight is stored as a small whole number plus a shared scale: weight ≈ whole number × scale. With 8 bits the whole numbers run from −127 to 127; with 4 bits only from −7 to 7. The lab offers both downloads (see the table below).
- **One token at a time, with a cache** ([advanced 3](03-kv-cache.md)). The attention blocks keep the keys and values of the last 64 tokens. The recurrence blocks keep one state of 256 numbers each.
- **A WebAssembly kernel.** Most of the work is multiplying by weight matrices. That runs in a small kernel written in C ([`flagship_kernel.c`](../tools/flagship_kernel.c)) and compiled to WebAssembly, with SIMD instructions (single instruction, multiple data) that work on several numbers at once. See *How the engine got faster* below. You can switch it off in the lab to compare.
- **A fixed memory.** Because the window drops old keys, memory stops growing after 64 tokens: about 35 KB, however long the text. Six attention blocks with a full cache would need 1.5 MB by token 1,000, and keep growing.

`tests/test_flagship_js.py` checks that the browser computes the same numbers as Python, to within 0.001.

### How the engine got faster

Each step below was measured on the same machine, in one session. (This round's machine was about twice as slow as v34's, where the v34 engine took 0.92 ms per token. Compare rows, not rounds.)

<!-- LADDER_TABLE -->
| engine | one token | per token in a batch of 5 | faster than plain JavaScript |
|---|--:|--:|--:|
| plain JavaScript | 13.09 ms | 12.60 ms | 1.0 × |
| WebAssembly SIMD, floats (v32) | 2.78 ms | 2.20 ms | 4.7 × |
| integer dot products, sums in memory | 2.96 ms | 1.68 ms | 4.4 × |
| integer dot products, sums in registers (v34) | 1.99 ms | 1.43 ms | 6.6 × |
| attention and gates in WebAssembly too (v35) | 1.20 ms | 0.79 ms | 10.9 × |

The 8-bit flagship with a full 64-token window, measured with Node.js on one CPU core of this workspace: best of 3 × 60 runs each, all in one session.
<!-- /LADDER_TABLE -->

- **Floats with SIMD: 4.7 times faster** than plain JavaScript. One instruction multiplies 4 numbers at once. This was the v32 engine.
- **Whole numbers instead of floats.** The weights are already 8-bit whole numbers. The kernel rounds each input to a whole number too, between −16,383 and 16,383 (so no sum can overflow). Then one instruction (`i32x4.dot_i16x8_s`) multiplies 8 pairs and adds them in pairs. No weight is ever turned into a float. The rounding error is tiny: the test against Python still passes to within 0.001.
- **But where the sums live matters.** The first integer kernel kept its running sums in an array in memory. Every step read and wrote that array, and one token took longer than with floats.
- **Sums in registers: 6.6 times faster** than plain JavaScript, and 1.4 times faster than v32 (the v34 engine). The kernel works on 4, 2 or 1 tokens at a time and keeps their running sums in SIMD registers, the processor's fastest storage.
- **Then the rest of the step: 10.9 times faster** (v35). A profile of v34 showed that once the multiplies were fast, plain JavaScript took half the time: attention over the cached keys (22%), and the sigmoids inside SwiGLU and the recurrence's gates (9%). These moved into the kernel too: attention 4 numbers at a time, and *exp* computed with a short polynomial (the Cephes recipe, accurate to about 1e-7). One token is now 1.6 times faster than v34. Now 60% of the time is the matrix multiplies again.
- **Applying the chat add-on moved too.** Adding A·B to every matrix and rounding to 8 bits took 1.6 seconds in JavaScript when the chat model loads; in the kernel, about 0.1 seconds.
- The kernel is about 250 lines of C, built with clang (`tools/build_kernel.sh`). A test rebuilds it and checks that the result is the same, byte for byte.

### What fewer bits cost

<!-- QUANT_TABLE -->
| weights | size | held-out loss | cost |
|---|--:|--:|--:|
| 32-bit floats (as trained) | 18.9 MB | 2.770 | 0 |
| 8-bit, one scale per column (in the lab) | 4.8 MB | 2.769 | 0 |
| 4-bit, one scale per column | 2.4 MB | 2.815 | +0.046 |
| 4-bit, one scale per 128 weights | 2.5 MB | 2.807 | +0.038 |
| 4-bit, one scale per 32 weights (in the lab) | 3.0 MB | 2.794 | +0.025 |
| 3-bit, one scale per 32 weights | 2.4 MB | 2.896 | +0.127 |
| 2-bit, one scale per 32 weights | 1.8 MB | 5.134 | +2.364 |

The flagship trained for 18,000 steps. Cost = loss with these weights minus loss with the 32-bit ones.
<!-- /QUANT_TABLE -->

- **8 bits are free.** The same loss to three decimals, at a quarter of the size.
- **4 bits cost a little, and groups halve the cost.** With one scale per column, the largest weight in each column sets the step size. Small weights then all round to the same few values: +0.046. With one scale per 32 weights: +0.025, for 0.5 MB more. (llama.cpp's popular Q4_0 format also uses groups of 32.)
- **Longer training makes fewer bits cost more.** After 9,000 steps, 4 bits in groups of 32 cost +0.015; after 18,000, +0.025. The weights now carry finer detail, and rounding wipes more of it out. Kumar and others (2024, *Scaling laws for precision*) found the same at large scale.
- **Below 4 bits it breaks.** 3 bits cost 0.127. With 2 bits, every weight is −1, 0 or 1 times its scale, and the model falls apart (5.13, worse than any model in advanced 1).

### Speculative decoding: what it takes to pay

[Advanced 4](04-speculative-decoding.md) let a small model guess tokens for a big one. The lab can do this with the flagship. The draft is a lesson-size hybrid (153 thousand parameters, the same tokenizer). It guesses a few tokens; the flagship checks all of them in one pass, keeps the ones it agrees with, and adds one token of its own. A hybrid adds one twist: when a guess is rejected, the recurrence state must go back too. So the engine saves each block's state after every token and restores it ([`flagship.js`](../docs/flagship.js), `rollback`).

It pays only if two things hold. Checking k guesses in one pass must cost much less than k single passes. And most guesses must be right. Both were measured:

<!-- SPEC_TABLE -->
| tokens in one pass | plain JavaScript, per token | WebAssembly SIMD, per token |
|:-:|--:|--:|
| 1 | 21.08 ms | 1.44 ms |
| 2 | 20.83 ms | 0.97 ms |
| 3 | 20.60 ms | 0.95 ms |
| 5 | 20.66 ms | 0.77 ms |
| 7 | 21.13 ms | 0.77 ms |

| engine | sampling | guesses per round | guesses kept | plain writing | with the draft | identical text |
|---|---|:-:|:-:|--:|--:|:-:|
| JavaScript | greedy | 2 | 47% | 31.13 ms/token | 49.90 ms/token | yes |
| JavaScript | greedy | 4 | 32% | 31.13 ms/token | 58.55 ms/token | yes |
| JavaScript | temperature 0.7 | 2 | 53% | 30.73 ms/token | 44.01 ms/token | – |
| JavaScript | temperature 0.7 | 4 | 38% | 30.73 ms/token | 58.45 ms/token | – |
| SIMD | greedy | 2 | 47% | 1.75 ms/token | 2.62 ms/token | yes |
| SIMD | greedy | 4 | 32% | 1.75 ms/token | 2.60 ms/token | yes |
| SIMD | temperature 0.7 | 2 | 53% | 2.00 ms/token | 3.05 ms/token | – |
| SIMD | temperature 0.7 | 4 | 37% | 2.00 ms/token | 3.37 ms/token | – |

Measured with Node.js on one CPU core, 8-bit flagship, best of 40 runs. The draft model takes 0.66 ms per token in JavaScript and 0.09 ms with SIMD. Five prompts, 60 tokens each. With sampling the text differs from run to run by design, so only greedy text can be compared.
<!-- /SPEC_TABLE -->

- **The text is identical.** With greedy decoding, speculative writing gives the flagship's own text, token for token, every time. A test checks this too.
- **Batching pays with SIMD, not at all without it.** In plain JavaScript, checking 5 tokens costs 5 times one: the arithmetic is the bottleneck. With SIMD each weight is loaded once for the whole batch, and the JavaScript around each pass is shared too: a token costs 0.77 ms instead of 1.44 in a batch of 5.
- **Still slower overall:** 2.62 against 1.75 ms per token, with 2 guesses per round. Too few guesses are kept (47%), and the batch saving does not cover the rejected guesses and the bookkeeping: saving and restoring states, and the draft's own steps. With 4 guesses per round it is no better.
- **Where it does pay:** on a graphics card, reading the weights from memory is the slow part, so checking 5 tokens costs about the same as one. That is the case [advanced 4](04-speculative-decoding.md) counted in passes. The same lesson as the parallel scan in [advanced 8](08-other-model-families.md): a trick that saves *passes* only saves *time* when a pass is the expensive part.

### A better draft: distillation

The draft above learned from the text: for each position, the one token that came next. A *distilled* draft learns from the flagship instead: its whole set of odds for every next token ([stage 8e](../stages/08_alignment/) used the same idea for answers). Same size, same text, same 3,000 steps; only the targets change.

<!-- DISTILL_TABLE -->
| draft (153 thousand parameters, 3,000 steps) | learns from | held-out loss | same top token as the flagship | sampled guess kept |
|---|---|--:|--:|--:|
| the study's draft | the next token in the text | 3.285 | 51% | 61% |
| **distilled draft** | the flagship's odds for every token | 3.217 | 59% | 68% |

On the novels' held-out text. "Sampled guess kept" is the average of the sum over tokens of min(p, q): the chance that speculative sampling keeps a guess.
<!-- /DISTILL_TABLE -->

- **More of its guesses match.** The distilled draft picks the flagship's top token 59% of the time, against 51%. A sampled guess is kept 68% of the time, against 61%. (The teacher is the 18,000-step flagship.)
- **It is also a better model on its own:** held-out loss 3.217 against 3.285, with the same size, text and steps. The flagship's odds carry more information than the one token that came next. They also say which other tokens were nearly as likely. This is *knowledge distillation* (Hinton and others, 2015), used for DistilBERT and for the smaller Gemma 2 models.
- **The lab uses the distilled draft.**

## A first step towards chat

A chat model answers questions. Stage 8 taught the lesson model with hand-written weather conversations. The flagship read novels, so its questions come from the novels. In *"Yes," said Elinor, smiling* the speaker is written right there. So every such line gives a question with a checkable answer:

> &lt;|user|&gt; "Is he quite gone away?" said Mrs. Bulstrode, anxiously but for **Who is speaking?** &lt;|assistant|&gt; **Mrs. Bulstrode**&lt;|end|&gt;

13,116 questions come from training paragraphs. The test uses 127 from held-out paragraphs, never seen. As in stage 8, only the answer counts in the loss ([`flagship_chat.py`](../transparent_transformer/flagship_chat.py)). These runs start from the 9,000-step library flagship: they came before the warm restart.

<!-- CHAT_TABLE -->
| model | question steps | ordinary text steps (replay) | right answers (held-out passages) | held-out loss on ordinary text |
|---|--:|--:|--:|--:|
| base flagship | 0 | 0 | 0% | 2.844 |
| fine-tuned, no replay | 800 | 0 | 81% | 3.474 |
| fine-tuned with replay, same total steps | 400 | 400 | 63% | 2.877 |
| **fine-tuned with replay, same question steps** | 800 | 800 | 80% | 2.875 |

13,116 training questions from training paragraphs; 127 test questions from held-out paragraphs. Right = the exact name. Recorded in v33, from the 9,000-step flagship, with answers cut at 8 tokens (3 of the 127 names are longer).
<!-- /CHAT_TABLE -->

- **Fine-tuning teaches the format.** The base flagship answers none: it has never seen &lt;|user|&gt; or &lt;|assistant|&gt;. After 800 question steps it names the speaker of 80% of passages it has never seen.
- **Without replay, it forgets how to write.** Trained on questions alone, its held-out loss on ordinary text jumps from 2.844 to 3.474: it lost much of what pretraining built. This is *catastrophic forgetting*, as in [stage 8](../stages/08_alignment/).
- **Replay fixes it for free.** Mixing an ordinary text step between question steps keeps the held-out loss at 2.875, with the same accuracy (80% against 81%). Halving the question steps instead costs accuracy (63%).
- **It partly recalls instead of reading.** Most mistakes are famous names from other books: *Kutuzov* for Konstantin Levin, *Mrs. Crawley* for Mrs. Weston. Asked about a passage with a name it never read, such as *"Come here at once!" cried Aleksander*, it answers *Agafea Mi…*, after Levin's old housekeeper in *Anna Karenina*. Copying exactly is attention's job ([advanced 8](08-other-model-families.md)), and a model this small leans on what it remembers. Real chat models face the same pull between reading the prompt and recalling their training. Bigger models and more varied training examples help.

### Reading, not recalling

The model above partly answers from memory. To see how much, every model below is tested on the same 127 held-out passages three ways: with the speaker's name as written; with another book's speaker swapped in (*"Is he quite gone away?" said Mrs. Pearl*); and with a made-up name of random letters (*said Mrs. Wentamsha*). Recall helps only with the first. Every run starts from the 18,000-step flagship and mixes in ordinary text (replay).

A second test, the *copy probe*, needs no question at all. A made-up name appears once in plain text, then starts again: *"Indeed?" said Dukofa. "I had been away a long time." Then Duk…* The score is the share of the name's later tokens the model predicts right. **The base flagship scores 4%.** After *Then W* it writes *illiam*, not the *Wenquinwen* it read one line earlier. It never learned to copy a name it does not know.

<!-- READ_TABLE -->
| what learns | names in the training questions | copying drills | question steps | numbers trained | real names | another book's names | made-up names | copy probe | held-out loss |
|---|---|:-:|--:|--:|--:|--:|--:|--:|--:|
| nothing (the base flagship) | – | – | 0 | 0 | 0% | 0% | 0% | 4% | 2.769 |
| every weight | another book's names | – | 800 | 4.72 million | 49% | 47% | 0% | 6% | 2.828 |
| LoRA, rank 8 | another book's names | – | 800 | 0.23 million | 24% | 17% | 0% | 4% | 2.808 |
| every weight | made-up names | lists | 800 | 4.72 million | 13% | 7% | 83% | 38% | 2.848 |
| LoRA, rank 8 | made-up names | lists | 800 | 0.23 million | 0% | 0% | 2% | 20% | 2.850 |
| every weight | a third of each | lists | 800 | 4.72 million | 89% | 50% | 10% | 47% | 2.862 |
| LoRA, rank 32 | a third of each | lists | 800 | 0.91 million | 90% | 64% | 32% | 61% | 2.922 |
| LoRA, rank 32, learning rate 0.001 | a third of each | lists | 800 | 0.91 million | 53% | 9% | 0% | 11% | 2.822 |
| **LoRA, rank 32 (in the lab)** | a third of each | lists | 1,600 | 0.91 million | 100% | 98% | 86% | 29% | 2.896 |
| LoRA, rank 32 | a third of each | lists and stories | 1,600 | 0.91 million | 97% | 86% | 83% | 99% | 3.030 |
| LoRA, rank 32, on the story-drilled flagship | a third of each | lists | 1,600 | 0.91 million | 99% | 99% | 87% | 28% | 2.894 |

The same 127 held-out passages each time, with the speaker's name as written, swapped for another book's speaker, or made up (random letters). Right = the exact name. Copy probe: the share of a new name's tokens (after its first) predicted right in plain text, when the name comes up a second time. Every run except the last starts from the 18,000-step flagship and mixes in ordinary text (replay): as many replay steps as question steps, and as many drill steps per drill. LoRA used a learning rate of 0.004 unless marked, every weight 0.001.
<!-- /READ_TABLE -->

- **Every model copies the first token, then recalls the rest.** All fine-tuned models get the first token of the name right 87–100% of the time. Then they finish it as a name they know: *Mrs. Plymdale* becomes *Mrs. Prince*, *Dantes* becomes *Dr. Darnay*. In the held-out passages most names are famous, so recall often works, and that hides the problem.
- **Swapping names is not enough.** Trained on another book's names, the model gets 47% of swapped names and none of the made-up ones. There are only 829 speakers in the training questions. That is few enough to memorise, so recall still works on the training questions, and the model never has to learn to copy.
- **Made-up names and a copying drill teach copying, and a new shortcut.** The drill is a list of names, then the same list again; only the repeat is scored, and only copying can predict it ([stage 11](../stages/11_harness/) tried the same drill on the lesson model). With it, the model names 83% of made-up speakers. But real names drop to 13%: it spells *Mrs. Bulstrode* as *Mrs. Bululat*. It learned what the training names look like (a consonant, a vowel, a consonant…) instead of only copying. Neural networks take any shortcut the data allows (Geirhos and others, 2020, *Shortcut learning*).
- **A third of each closes most shortcuts.** Real, swapped and made-up names in equal parts, with the drill: 89–90% right on real names, 50–64% on swapped ones and 10–32% on made-up ones (800 question steps). The copy probe goes from 4% to 47–61%. Copying a whole new name is what an *induction head* does (Olsson and others, 2022; [stage 11](../stages/11_harness/)). The drill grows one where pretraining had not.
- **Twice the training reaches the goal.** With 1,600 question steps instead of 800 (4,800 steps in all), the LoRA model names 100% of real speakers, 98% of swapped ones and 86% of made-up ones. The goal was 80% on made-up names. Its misses are near-copies: *Fihenuv* becomes *Fiheresuv*, *Tuvu Ruru* stops at *Tuvu*. For *"Come here at once!" cried Aleksander* it now answers *Alexander*: one letter off, where the 800-step model said *Amelia*.
- **The skill narrows to the question.** The copy probe in plain text falls from 61% to 29% with the longer training. The model got better at copying inside a question and worse at copying anywhere else. What a model learns is tied to the format it practised. It also costs 0.13 in held-out loss on ordinary text (2.769 to 2.896).

### Copying in pretraining: lists no, stories yes

Could the base model learn to copy before any questions? The flagship trained 3,000 more steps on the library, with every fourth step a drill instead of ordinary text, at a gentle learning rate (`--drill-pretrain list` or `story`). Two kinds of drill:

- **Lists:** the list of names, then the same list again, as above.
- **Stories:** a short piece of a book where a character's name comes back within a few lines, with that name swapped for a made-up one (*"…the awakened wrath of Dukofa. But to my astonishment, he sat down again… quite used to impenitent Dukofa"*). Only the name's later appearances count in the loss, and only copying can predict them.

<!-- DRILL_TABLE -->
| drill in pretraining | steps that are drill | peak learning rate | steps | held-out loss | copy probe |
|---|:-:|--:|--:|--:|--:|
| lists, gentle | 1 in 4 | 0.0003 | 3,000 | 2.769 → 2.769 | 4% → 5% |
| lists, stronger | 1 in 3 | 0.001 | 1,000 | 2.769 → 2.850 | 4% → 5% |
| stories, gentle | 1 in 4 | 0.0003 | 3,000 | 2.769 → 2.793 | 4% → 24% |

Each starts from the 18,000-step flagship and continues on the library. The stronger run was stopped at 1,000 steps.
<!-- /DRILL_TABLE -->

- **Lists taught lists.** The model got better at the drill itself (46% of the repeated lists right, against 30% before), but the copy probe stayed at 5%. A stronger run only raised the held-out loss.
- **Stories taught copying.** The probe rose steadily, from 4% to 24%, for 0.024 more held-out loss. Practice in the same kind of text as the test is what transferred. The goal was 30% for at most 0.02, so this is close but not there.
- **It did not make the chat model better.** Fine-tuned on top of the story-drilled flagship (last row of the table above), the chat add-on scores 99%, 99% and 87%, about the same as from the ordinary flagship, and its probe again ends near 28%.

### Copying that stays general: the story drill in chat

The 4,800-step add-on reads names inside a question but copies only 29% of a new name in plain text. So one more run adds the story drill to the chat training: question, replay, list drill and story drill take turns (6,400 steps).

- **The probe jumps to 99%.** The model now copies a new name in ordinary prose almost every time. And it still names 97% of real speakers, 86% of swapped ones and 83% of made-up ones.
- **But it costs:** held-out loss on ordinary text rises to 3.030, against 2.896 without the story drill. The add-on spends its capacity on copying, and predicting ordinary text suffers.
- **So the lab keeps the 4,800-step add-on.** It is better at the question it is asked, and better at ordinary text. The two goals pull against each other in a model this small: one more example of the trade-offs every fine-tune makes.

### LoRA: chat as a small add-on

Full fine-tuning changes all 4.7 million weights. A browser that already has the flagship would need a second 4.8 MB file. *LoRA* (low-rank adaptation, Hu and others, 2021) freezes the flagship and learns a small change to each weight matrix: W + A·B, where A has r columns and B has r rows ([`lora.py`](../transparent_transformer/lora.py); the math is in [math 6](../math/06-efficiency-math.md)). The three chat tokens' rows of the token table are trained in full, because the base model never saw them.

- **Rank 8 (228 thousand numbers, 5%) learns less.** Trained on swapped names, it gets 24% of real names, against 49% when every weight learns. With the drill, it gets 2% of made-up names, against 83%. Biderman and others (2024) found the same at scale: *LoRA learns less and forgets less*.
- **Rank 32 (910 thousand numbers, 19%) does best of all here:** 90% real, 64% swapped, 32% made-up after 800 question steps. On equal terms it is worse: at the full-weights learning rate (0.001) it gets 53% real, 9% swapped and 0% made-up, against 89%, 50% and 10% when every weight learns. LoRA needs a higher learning rate (here 0.004), which is the usual advice for it.
- **It ships as a 1.8 MB add-on.** [`tools/export_chat.py`](../tools/export_chat.py) writes A and B as 16-bit floats. The lab downloads them with the 8-bit flagship, adds A·B to each matrix and rounds to 8 bits again. The lab runs the 4,800-step add-on: after the rounding it still gets 100% of real names, 98% of swapped and 86% of made-up ones. A test checks that the browser gives the same answers as Python.
- **The gradient needs no new code.** The model already computes the gradient of each full matrix. By the chain rule, A's gradient is that times Bᵀ, and B's is Aᵀ times it. Real LoRA libraries skip the full gradient to save memory; the numbers are the same.

Try it in the [advanced lab](https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/advanced.html#flagship), or: `python -m transparent_transformer.flagship_chat --ask '"Yes," said Elinor, smiling.'` (no training needed: it uses the add-on in `docs/`).

## What it writes

Three prompts for the library flagship after 18,000 steps, sampled at temperature 0.8 with a fixed seed (the first try, not picked):

> **It was a dark night, and** I was tired and dark. It hadn't been a very parley, but I had the first time to receive. When I had been beside him, I wouldn't say anything, and he was at the sight of the house.'

> **"I do not know," said** Estella, looking round at him, "I am in your life's life. And then I will not be able to come out."<br>"I have not heard of her, but you have never come to believe that I have no chance."

> **The house** in the apartments of the French, he came to the divans.<br>The old man was retreating to the country, and the prince, stopping to look with a sense of troubling involuntarily toward the carriage

Names now come from many books (Estella from *Great Expectations*, a prince and the French from *War and Peace*). Always taking the single most likely token (temperature 0) gives flatter text that repeats itself: *"The house, and the prince, who had been in the country, had been able to return to the country… I am not afraid of it. I am not afraid of it."*

It writes like a model that has read 34 novels and no more. The grammar holds, names and dialogue appear, but the story wanders. The library showed chapter 1's lesson directly: what this model needed next was more text, not more size. ChatGPT-class models train on about a million times more text than the library ([advanced 5](05-from-this-model-to-chatgpt.md)).

## What this test does not show

- **One run each.** The flagships are too slow to train twice here. The study at the lesson size has two runs each.
- **A few budgets.** The comparison ran at 3,000 and 9,000 steps on the novels, and 9,000 and 18,000 steps on the library. The hybrid's lead went 0.19, 0.08, 0.12, 0.10: it moves with the budget, so it is not one fixed number.
- **Timings on one machine.** The browser numbers come from Node.js on one CPU core of this workspace. Your browser and processor will give different times; the lab measures them live.
- **The curve is extrapolated.** It was fitted up to 2.8 million parameters; the flagship has 4.7 million.

## Run it

```bash
python data/get_books.py                                     # once: the novels
python -m transparent_transformer.hybrid --study             # step 1: both hybrids, 2 runs each, plus the copy task (about 30 minutes)
python -m transparent_transformer.hybrid --flagship          # step 2: the flagship (about an hour on one core; resumable)
python -m transparent_transformer.hybrid --flagship attention   # its rival (about an hour; can run at the same time)
python -m transparent_transformer.hybrid --long              # reading 256 tokens, with and without a sliding window
python -m transparent_transformer.hybrid --flagship --steps 9000             # three times longer (about 3 hours)
python -m transparent_transformer.hybrid --flagship attention --steps 9000   # its rival, the same (can run at the same time)
python data/get_library.py                                   # once: 26 more novels (28 MB)
python -m transparent_transformer.hybrid --flagship --corpus library --steps 9000             # seven times more text (about 3 hours)
python -m transparent_transformer.hybrid --flagship attention --corpus library --steps 9000   # its rival, the same
python -m transparent_transformer.hybrid --distill           # a distilled draft for speculative decoding (about 25 minutes)
python tools/export_flagship.py                              # 8-bit and 4-bit weights for the browser, and the table of bits
node tools/bench_flagship.js                                 # speed of the browser engine (JavaScript and WebAssembly SIMD), and speculative decoding
bash tools/build_kernel.sh                                   # only if you change tools/flagship_kernel.c (needs clang with the wasm32 target)
python -m transparent_transformer.hybrid --flagship --corpus library --steps 9000 --more   # 9,000 steps more (warm restart; also --flagship attention)
python -m transparent_transformer.flagship_chat              # chat: LoRA rank 32, mixed names, replay and copying drill (about 1.5 hours; works without training the flagship)
python -m transparent_transformer.flagship_chat --method full --names swapped --no-copy --question-steps 800   # any other row of the table (see --help)
python -m transparent_transformer.flagship_chat --drill-pretrain story   # a copying drill in pretraining (list or story)
python tools/export_chat.py                                  # the chat add-on for the browser (1.8 MB)
python tools/make_advanced.py                                # put the numbers in this page and the lab
python -m transparent_transformer.hybrid --write "It was a dark night, and"   # works without training: it uses the 8-bit copy in docs/
```

Code: [`hybrid.py`](../transparent_transformer/hybrid.py) (the model, the study, the flagship and the curve), [`flagship_chat.py`](../transparent_transformer/flagship_chat.py) and [`lora.py`](../transparent_transformer/lora.py) (chat), [`export_flagship.py`](../tools/export_flagship.py), [`export_chat.py`](../tools/export_chat.py) and [`docs/flagship.js`](../docs/flagship.js) (the browser engine).

## Check yourself

<details><summary><b>The flagship has 2 attention blocks with 2 key-value groups of 32 numbers each, and 4 recurrence blocks with states of 256 numbers. How much memory does it carry while writing token 1,000 with a 64-token window? (2 bytes per number.)</b></summary>

> Attention: 2 blocks × (keys and values) 2 × 64 numbers × 64 tokens × 2 bytes = 32,768 bytes. Recurrence: 4 × 256 × 2 bytes = 2,048 bytes. About 35 KB in total, and the same at token 1,000,000.

</details>

<details><summary><b>Why does a sliding window let the attention blocks read past their training length?</b></summary>

> RoPE makes attention depend only on how far apart two tokens are. With a 64-token window, every distance is between 0 and 63, all seen in training. Anything older reaches the model through the recurrence blocks instead.

</details>

<details><summary><b>The curve's floor E is about 3.08. What does it mean if a model scores below it?</b></summary>

> That no GPT-2-style model of any size could match it with the same training. The design is worth more than any number of extra parameters, at this budget.

</details>
