# 📈 Advanced track: scale it up

The twelve stages build a whole chat model with 153,344 parameters. These nine chapters show what changes on the way to models like ChatGPT. Each one is tested on models in this repository. Every gradient is still written by hand.

<p align="center"><a href="https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/advanced.html"><img src="https://img.shields.io/badge/📈%20advanced%20lab-in%20your%20browser-FFB238?style=for-the-badge" alt="advanced lab: in your browser"></a>
<a href="https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/parameters.html"><img src="https://img.shields.io/badge/📏%20parameters-GPT--2%20to%20Mixtral-5CC8FF?style=for-the-badge" alt="parameters explorer"></a></p>

| | chapter | the question | what we test |
|:-:|---|---|---|
| 1 | [**More parameters**](01-more-parameters.md) | what do more parameters buy? | six sizes, from 39 thousand to 2.8 million parameters, on a small text and on 40 times more |
| 2 | [**The modern block**](02-the-modern-block.md) | what changed between GPT-2 and today's open models? | four changes, switched on one at a time |
| 3 | [**The KV cache**](03-kv-cache.md) | why doesn't chat re-read the whole conversation for every word? | the same text with 53 steps of work instead of 1,425 |
| 4 | [**Speculative decoding**](04-speculative-decoding.md) | can a small model write for a big one without changing a word? | the same text with about a quarter of the big model's work |
| 5 | [**From this model to ChatGPT**](05-from-this-model-to-chatgpt.md) | what is different at scale? | every stage, next to published numbers |
| 6 | [**Mixture of experts**](06-mixture-of-experts.md) | can a model hold more without more work per token? | 4 experts per block against two plain models, and what each expert learned |
| 7 | [**Long context**](07-long-context.md) | how does a model read past its training length? | reading 256 tokens after training on 64, and two fixes |
| 8 | [**Other model families**](08-other-model-families.md) | is the transformer the only way? | an RNN, an LSTM, a Mamba-like recurrence and word-count tables against two transformers |
| 9 | [**The flagship**](09-the-flagship.md) | what is the best model we can build and run? | a 4.7-million-parameter hybrid of attention and recurrence, against an all-attention rival and a scaling curve; runs in your browser in under a millisecond per token; answers "who is speaking?" with a 1.8 MB LoRA add-on |

**Before you start:** read stages 4 (the transformer), 5 (attention), 6 (pretraining) and 10 (output). Each chapter opens with a 30-second summary. So you can also skim them first.

**Run everything:**

```bash
python -m transparent_transformer.scaling                  # chapter 1, weather text (resumable; up to an hour)
python data/get_books.py                                   # once: eight public-domain novels (4.6 MB)
python -m transparent_transformer.scaling --corpus books   # chapter 1, the novels (a few hours)
python -m transparent_transformer.modern --corpus books    # chapter 2 (6 designs x 2 runs; --seeds 0 and --seeds 1 can run in parallel)
python -m transparent_transformer.inference                # chapters 3 and 4 (a minute)
python -m transparent_transformer.moe                      # chapter 6 (about an hour)
python -m transparent_transformer.long_context             # chapter 7 (about 15 minutes)
python -m transparent_transformer.ngram --books            # chapter 8, count tables (a minute)
python -m transparent_transformer.recurrent                # chapter 8, RNN, LSTM and recurrence (about 30 minutes)
python -m transparent_transformer.recurrent --longer       # chapter 8, five times longer training (about 45 minutes)
python -m transparent_transformer.hybrid --study           # chapter 9, which hybrid (about 30 minutes)
python -m transparent_transformer.hybrid --flagship        # chapter 9, the flagship (about an hour; --flagship attention trains its rival)
python -m transparent_transformer.hybrid --long            # chapter 9, reading long texts with a sliding window
python -m transparent_transformer.hybrid --flagship --steps 9000   # chapter 9, three times longer (about 3 hours; also --flagship attention --steps 9000)
python data/get_library.py                                 # once: 26 more public-domain novels (28 MB)
python -m transparent_transformer.hybrid --flagship --corpus library --steps 9000   # chapter 9, seven times more text (about 3 hours; also --flagship attention ...)
python -m transparent_transformer.hybrid --distill         # chapter 9, a distilled draft for speculative decoding (about 25 minutes)
python -m transparent_transformer.hybrid --flagship --corpus library --steps 9000 --more   # chapter 9, 9,000 steps more (warm restart; about 3 hours)
python -m transparent_transformer.flagship_chat            # chapter 9, chat as a LoRA add-on that reads names (about 1.5 hours; see --help for the other runs)
python -m transparent_transformer.flagship_chat --drill-pretrain story   # chapter 9, a copying drill in pretraining (list or story; about 1.5 hours)
python tools/export_chat.py                                # chapter 9, the chat add-on for the browser (1.8 MB)
python tools/export_flagship.py                            # chapter 9, 8-bit and 4-bit weights for the browser
node tools/bench_flagship.js                               # chapter 9, speed in the browser engine and speculative decoding
python tools/make_advanced.py                              # put the results in the chapters and the advanced lab
```

The code: [`scaling.py`](../transparent_transformer/scaling.py), [`modern.py`](../transparent_transformer/modern.py) (the modern block and mixture of experts), [`inference.py`](../transparent_transformer/inference.py), [`moe.py`](../transparent_transformer/moe.py), [`long_context.py`](../transparent_transformer/long_context.py), [`recurrent.py`](../transparent_transformer/recurrent.py), [`ngram.py`](../transparent_transformer/ngram.py) and [`hybrid.py`](../transparent_transformer/hybrid.py), [`flagship_chat.py`](../transparent_transformer/flagship_chat.py) and [`lora.py`](../transparent_transformer/lora.py). Every backward pass is checked against numerical gradients in `tests/`.
