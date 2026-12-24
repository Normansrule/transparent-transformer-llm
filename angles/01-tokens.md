<sub>[🔭 All angles](README.md) · lesson: [2 Tokenization](../stages/02_tokenizer/) · try it: [angles explorer](https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/angles.html#tokens) · [next: 2 Embeddings →](02-embeddings.md)</sub>

# 🔭 1 · Tokens: cutting text into pieces

> **In one sentence:** a tokenizer turns text into a short list of whole numbers by repeatedly gluing together the most common neighbouring pair, which makes it a compression algorithm, a rough theory of word parts, and the first place where a model can be unfair or blind.

```math
(a^{\star}, b^{\star}) = \arg\max_{(a,b)} \operatorname{count}(a\,b) \qquad\Longrightarrow\qquad \text{replace every } a^{\star}b^{\star} \text{ by a new symbol}, \quad |V| = 256 + \#\text{merges} + \#\text{special}
```

| lens | the same idea, in one line |
|---|---|
| 🗣️ plain words | cut text into the pieces you see most often, so common words are one piece and rare words several |
| 📡 information | a token is a symbol in a code; Byte Pair Encoding (BPE) was invented in 1994 to compress files |
| 🔤 language | token frequencies follow Zipf's law, but BPE pieces are not the morphemes a linguist would choose |
| 💻 computing | fewer tokens means fewer steps; a bigger vocabulary means a bigger embedding table and output layer |
| 🧠 brain and mind | skilled readers also take in familiar words as wholes, not letter by letter |
| ⚖️ the critics | tokenizers make some languages cost more and hide individual letters from the model |
| 🔬 measured | 3.98 characters per token; ' strawberry' becomes 7 pieces; Zipf slope 1.00 |

## 🗣️ Plain words

A computer receives text as bytes, numbers from 0 to 255 ([lesson 1](../stages/01_input/)). Feeding bytes one at a time would make every sentence very long. The tokenizer looks through the training text, finds the pair of neighbouring symbols that appears most often, and gives that pair its own new symbol. Then it does it again, and again, 509 times here, until it has a vocabulary of 768 pieces. Common words like ` summer` end up as a single piece; a word it never saw, like ` strawberry`, falls apart into small pieces.

## 📡 Information theory

Byte Pair Encoding was published by Philip Gage in 1994 as a **data compression** algorithm [1], and was borrowed for translation by Sennrich, Haddow and Birch in 2016 [2]. From this angle the tokenizer is a dictionary coder: frequent strings get short codes.

Every token costs the model one prediction step, and a prediction over $`|V|`$ choices carries at most $`\log_2 |V|`$ bits:

```math
\text{bits per character} \;\le\; \frac{\log_2 |V|}{\text{characters per token}} = \frac{\log_2 768}{3.98} = \frac{9.58}{3.98} \approx 2.41
```

That is the worst case, a model that guesses uniformly. The trained model reaches 0.116 bits per character ([page 3](03-next-token-prediction.md)). The tokenizer sets the **unit** of prediction; the model decides how many bits each unit really needs.

The trade-off is a classic one. A larger vocabulary means fewer, longer tokens (shorter sequences) but a larger table and a harder choice at every step. Byte-level models such as ByT5 [6] and MegaByte [7] go to the other extreme: no merges at all, longer sequences.

## 🔤 Language

**Zipf's law** [3]: in natural text the $`r`$-th most common word appears with frequency roughly proportional to $`1/r^{s}`$ with $`s \approx 1`$:

```math
f(r) \propto r^{-s} \quad\Longleftrightarrow\quad \log f = -s \log r + c
```

A straight line on a log–log plot. On this repository's corpus the slope over the 200 most common items is **1.14 for words** and **1.00 for tokens**: BPE's pieces inherit the same heavy-tailed shape.

**Morphemes** are the smallest units of meaning (`un` + `believ` + `able`). BPE pieces are chosen by frequency, not meaning, so they often cut across morphemes. Bostrom and Durrett [4] found that a different tokenizer, the unigram language model used in SentencePiece [5], produces pieces closer to morphology and slightly better downstream results.

## 💻 Computing and hardware

The vocabulary size shows up twice in the model: once as the embedding table ($`V \times d`$ numbers) and once as the output layer that scores every token. Here they are the same table ([weight tying](07-residual-stream.md)):

```math
768 \times 64 = 49{,}152 \text{ parameters} = 32.1\% \text{ of the model's } 153{,}344
```

In large models the share is small, because the transformer blocks grow with $`d^2`$ while the table grows with $`d`$. Sequence length matters even more: attention costs grow with the square of the number of tokens ([page 5](05-attention.md)), so a tokenizer that saves 20% of tokens saves about 36% of attention work.

## 🧠 Brain and mind

Reicher (1969) demonstrated the **word superiority effect** under controlled conditions (Cattell had noticed a related advantage in 1886): a letter is recognised faster inside a real word than alone or in a non-word [8]. Skilled readers process familiar words as units, much as a tokenizer gives common words a single symbol. The analogy has limits: people can still see the letters when they need to; a language model is handed only the token number.

## 🏛️ History

| year | step |
|:-:|---|
| 1994 | Gage publishes Byte Pair Encoding as a compression method [1] |
| 2016 | Sennrich, Haddow and Birch use it for rare words in neural machine translation [2] |
| 2018 | SentencePiece makes tokenizers language-independent, working on raw text [5] |
| 2019 | GPT-2 uses byte-level BPE, so any string can be encoded with no "unknown" token [9] |
| 2021–23 | byte-level models (ByT5, MegaByte) try to drop tokenizers entirely [6, 7] |

## ⚖️ The critics

- **Unfair prices.** Petrov and colleagues measured that the same text can need many times more tokens in some languages than in English, so speakers of those languages pay more, wait longer and fit less into the context window [10].
- **Letter blindness.** "How many r's are in strawberry?" is hard for a model that receives ` st`, `r`, `a`, `w`, `b`, `er`, `ry` as seven numbers and never sees the letters inside them. Karpathy's tokenizer lecture traces many odd model failures to this one step [11].
- **The other side:** removing the tokenizer is expensive, because sequences become about four times longer. Most current large models still use BPE-style tokenizers.

## 🔬 Measured on this model

`python angles/measure.py` re-measures every number here.

| quantity | value |
|---|---|
| training text | 187,655 characters → 47,097 tokens |
| characters per token | **3.98** |
| vocabulary entries used at least once | 400 of 768 |
| first merge learned | ` ` + `i` → ` i` (seen 6,487 times), then ` a` (4,186), then `he` (3,570) |
| ` Los Angeles` | 2 tokens: ` Los`, ` Angeles` |
| ` strawberry` (never in the corpus) | **7 tokens**: ` st`, `r`, `a`, `w`, `b`, `er`, `ry` |
| Zipf slope, top 200 | words 1.14, tokens 1.00 |

## 🧩 Misconceptions

- **"A token is a word."** Sometimes. Here ` Monday` is three tokens (` M`, `ond`, `ay`) because the corpus rarely mentions days.
- **"The model reads letters."** It reads token numbers. Letters are only visible if the model has learned, from data, which letters each token contains.
- **"The tokenizer is learned with the model."** It is trained first, separately, and then frozen ([lesson 2](../stages/02_tokenizer/)).

## 🔗 Where the angles meet

Compression (📡) says merge frequent pairs; Zipf (🔤) explains why that works so well, because a few pairs are extremely common; computing (💻) says the result shortens sequences and so cuts attention cost by the square; the critics (⚖️) point out that "frequent" means frequent *in the training text*, which is why the same rule is efficient for one language and costly for another.

## ✅ Check yourself

<details><summary>Why does ` strawberry` become seven pieces but ` summer` only one?</summary>

BPE only creates a symbol for pairs it saw often. ` summer` appears thousands of times in the corpus; ` strawberry` never does, so it is built from small, generic pieces.
</details>

<details><summary>Your vocabulary doubles from 768 to 1,536. What happens to the embedding table, and roughly to sequence length?</summary>

The table doubles to 98,304 numbers. Sequences get somewhat shorter, because longer common strings get their own symbols, but the gain shrinks with each doubling (Zipf: the newly added tokens are rarer).
</details>

<details><summary>What is the largest number of bits a single prediction over this vocabulary can carry?</summary>

$`\log_2 768 = 9.58`$ bits.
</details>

## 📚 References

1. 📡 **article** · Gage, P. (1994). [A New Algorithm for Data Compression](https://en.wikipedia.org/wiki/Byte_pair_encoding). *The C Users Journal.* The original Byte Pair Encoding, as compression.
2. 🏛️ **paper** · Sennrich, R., Haddow, B., Birch, A. (2016). [Neural Machine Translation of Rare Words with Subword Units](https://arxiv.org/abs/1508.07909). *ACL.* BPE enters language modelling.
3. 🔤 **reference** · [Zipf's law](https://en.wikipedia.org/wiki/Zipf%27s_law). Zipf, G. K. (1949), *Human Behavior and the Principle of Least Effort.*
4. 🔤 **paper** · Bostrom, K., Durrett, G. (2020). [Byte Pair Encoding is Suboptimal for Language Model Pretraining](https://arxiv.org/abs/2004.03720). *Findings of EMNLP.*
5. 💻 **paper** · Kudo, T., Richardson, J. (2018). [SentencePiece: A simple and language independent subword tokenizer](https://arxiv.org/abs/1808.06226). *EMNLP demo.*
6. 💻 **paper** · Xue, L. et al. (2022). [ByT5: Towards a token-free future with pre-trained byte-to-byte models](https://arxiv.org/abs/2105.13626). *TACL.*
7. 💻 **paper** · Yu, L. et al. (2023). [MEGABYTE: Predicting Million-byte Sequences with Multiscale Transformers](https://arxiv.org/abs/2305.07185).
8. 🧠 **reference** · [Word superiority effect](https://en.wikipedia.org/wiki/Word_superiority_effect). Reicher, G. M. (1969), *Journal of Experimental Psychology.*
9. 🏛️ **paper** · Radford, A. et al. (2019). [Language Models are Unsupervised Multitask Learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf). The GPT-2 paper; byte-level BPE.
10. ⚖️ **paper** · Petrov, A. et al. (2023). [Language Model Tokenizers Introduce Unfairness Between Languages](https://arxiv.org/abs/2305.15425). *NeurIPS.*
11. 🗣️ **video** · Karpathy, A. (2024). [Let's build the GPT Tokenizer](https://www.youtube.com/watch?v=zduSFxRajkE). Two hours, from scratch, with the failure cases.

<sub>[🔭 All angles](README.md) · [next: 2 Embeddings →](02-embeddings.md)</sub>
