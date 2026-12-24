<sub>[🔭 All angles](README.md) · lesson: [3 Embedding](../stages/03_embedding/) · math: [chapter 4, §4.8](../math/04-backprop-through-the-transformer.md) · try it: [angles explorer](https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/angles.html#embeddings) · [← 1 Tokens](01-tokens.md) · [next: 3 Next-token prediction →](03-next-token-prediction.md)</sub>

# 🔭 2 · Embeddings: meaning as a place

> **In one sentence:** each token id is swapped for a learned list of 64 numbers, a point in 64-dimensional space, and training moves words that appear in similar company close together, which is a linguistic theory from the 1950s, a matrix factorisation, and a map you can compare with maps measured in the human brain.

```math
\mathbf{e}_i = W_E[i] = \mathbf{1}_i^{\top} W_E \in \mathbb{R}^{64}, \qquad \cos(\mathbf{a}, \mathbf{b}) = \frac{\mathbf{a}^{\top}\mathbf{b}}{\lVert\mathbf{a}\rVert\,\lVert\mathbf{b}\rVert}
```

| lens | the same idea, in one line |
|---|---|
| 🗣️ plain words | every token gets a home in a space; similar words end up as neighbours |
| 🔤 language | "you shall know a word by the company it keeps": meaning from context |
| 📐 geometry | similarity is an angle; directions can carry features; everything leans one way |
| 🎲 statistics | word vectors implicitly factorise a table of how often words co-occur |
| 🧠 brain and mind | concept cells, and semantic maps across the cortex measured with word vectors |
| 💻 computing | a lookup (a gather), no multiplications; 32% of this model's parameters |
| ⚖️ the critics | embeddings absorb the biases of their text; famous analogies are fragile |
| 🔬 measured | ' hot' sits next to ' warm', ' mild' and ' cold'; ' Paris' next to other cities |

## 🗣️ Plain words

A token number like 412 means nothing by itself. The model keeps a table with one row of 64 numbers for every token and simply looks the row up. At the start the rows are random. Training nudges them so that the model predicts well, and the easiest way to predict well is to give tokens that behave alike similar rows. After training, ` Paris` lives near ` London` and ` Moscow`, because all three appear in the same kinds of sentences.

## 🔤 Language

The **distributional hypothesis**: Zellig Harris argued in 1954 that words occurring in similar environments have similar meanings [1], and J. R. Firth put it as "you shall know a word by the company it keeps" (1957) [2]. Nobody tells the model that Paris is a city. It infers it from the company: *"The climate of ___ is"*, *"Summer in ___ is"*.

The same theory explains a famous weakness: **antonyms keep the same company.** "Hot" and "cold" fill the same slot (*"Summer in X is ___"*), so they end up close. Measured here: ` cold` is the third-nearest neighbour of ` hot`.

## 📐 Geometry

Similarity is measured as the **cosine of the angle** between two vectors, which ignores their length. Two further geometric facts matter:

- **Directions as features.** If a direction in the space consistently separates, say, temperatures from city names, adding or subtracting along it changes that feature. This is the idea behind the analogy $`\mathbf{e}_{\text{king}} - \mathbf{e}_{\text{man}} + \mathbf{e}_{\text{woman}} \approx \mathbf{e}_{\text{queen}}`$ [4].
- **Anisotropy.** In trained models, vectors tend to share a common direction, so even unrelated words have positive cosine [5]. Here random pairs average **0.165**, not 0, and weather words average 0.238. A similarity of 0.4 is therefore less impressive than it looks.

## 🎲 Probability and statistics

Levy and Goldberg showed that word2vec's skip-gram training implicitly factorises a matrix of shifted **pointwise mutual information** [6]:

```math
\mathbf{w}_i^{\top}\mathbf{c}_j \approx \operatorname{PMI}(i, j) - \log k, \qquad \operatorname{PMI}(i,j) = \log \frac{p(i, j)}{p(i)\,p(j)}
```

So an embedding is a compressed summary of co-occurrence statistics. GloVe makes this explicit by fitting log co-occurrence counts directly [7]. A transformer's embedding table is trained end to end rather than by this formula, but the same pressure applies: tokens that are interchangeable in context get interchangeable rows.

## 🧠 Brain and mind

Two very different pictures of how a brain might store "Paris":

- **Concept cells.** Quian Quiroga and colleagues recorded single neurons in the human medial temporal lobe that fired for one specific person or place across photos, drawings and written names, the so-called "Jennifer Aniston neuron" [8].
- **Distributed maps.** Huth and colleagues had people listen to stories in a scanner and used word-embedding features to predict brain activity. Meaning turned out to be spread across large "semantic maps" tiling the cortex, with related concepts in neighbouring regions [9].

A 64-number embedding is the distributed picture: no single number means "city". The [sparse autoencoder](../interpretability/) finds directions that behave more like concept cells.

Psychology had a coordinate theory of meaning even earlier: Osgood's **semantic differential** (1957) placed words on scales such as good–bad and strong–weak, and found that a few dimensions explained most ratings [10].

## 💻 Computing and hardware

An embedding is a **gather**: copy row $`i`$ of a table. Multiplying a one-hot vector by $`W_E`$ gives the same answer but would waste $`768 \times 64`$ multiplications to pick one row. The backward pass is a **scatter-add** (`np.add.at`): only the rows of tokens in the batch receive gradient ([math §4.8](../math/04-backprop-through-the-transformer.md)).

| table | shape | parameters | share |
|---|---|--:|--:|
| tokens | 768 × 64 | 49,152 | 32.1% |
| positions | 64 × 64 | 4,096 | 2.7% |

The token table is used twice, as input and as output layer (**weight tying**, Press and Wolf [11]).

**Positions.** This model learns one vector per position. Measured: neighbouring positions have cosine **0.88**, positions 32 apart **−0.48**. The model invented a smooth, wave-like code on its own, reminiscent of the sine waves the original transformer used by design [12]. Many current models instead rotate queries and keys by position (rotary embeddings) [13].

## 🏛️ History

| year | step |
|:-:|---|
| 1954–57 | Harris and Firth: meaning from distribution [1, 2]; Osgood measures meaning on scales [10] |
| 1990 | Latent Semantic Analysis compresses word–document counts with a matrix factorisation |
| 2003 | Bengio and colleagues learn word vectors inside a neural language model [14] |
| 2013 | word2vec makes embeddings fast, and the analogy demos famous [3, 4] |
| 2014 | GloVe [7]; Levy and Goldberg connect them to PMI [6] |
| 2017 | the transformer learns embeddings jointly with everything else [12] |

## ⚖️ The critics

- **Bias in, bias out.** Bolukbasi and colleagues found analogies like "man is to computer programmer as woman is to homemaker" in news-trained vectors [15]; Caliskan and colleagues showed embeddings reproduce the associations of human implicit-bias tests [16]. The distributional hypothesis learns society's company too.
- **Analogies are fragile.** Linzen showed that analogy benchmarks are partly solved by simply returning a neighbour of one input word [17]. Here the analogy $`\text{hot} - \text{summer} + \text{winter}`$ ranks ` cold` only **11th**; the top answers are ` often`, ` very`, ` warm`. A 64-number space trained on one small corpus has not organised itself that cleanly.

## 🔬 Measured on this model

| query | five nearest tokens by cosine |
|---|---|
| ` hot` | ` warm` 0.453 · ` mild` 0.452 · ` cold` 0.421 · ` sunny` 0.368 · ` cool` 0.332 |
| ` Paris` | ` London` 0.563 · ` Moscow` 0.533 · ` Miami` 0.528 · ` Seattle` 0.512 · ` Honolulu` 0.502 |
| ` sunny` | ` stormy` 0.520 · ` cloudy` 0.458 · ` dry` 0.421 · ` rainy` 0.407 · ` windy` 0.395 |
| ` summer` | ` winter` 0.394 · ` it` 0.351 · ` In` 0.315 · ` Mumbai` 0.279 · ` degrees` 0.258 |

| quantity | value |
|---|---|
| mean cosine among 10 weather words | 0.238 |
| mean cosine of random token pairs | 0.165 (anisotropy) |
| rank of ` cold` for hot − summer + winter | 11 |
| position vectors: neighbours / 32 apart | 0.88 / −0.48 |

## 🧩 Misconceptions

- **"Each of the 64 numbers means something."** Features are directions, usually mixtures of many coordinates ([page 6](06-mlp.md), superposition).
- **"Close means synonymous."** Close means *used in similar places*. Opposites and members of the same category (` sunny`, ` stormy`) are close too.
- **"The embedding is the token's meaning."** It is only the starting point. Attention and the MLPs rewrite each vector according to its context, so ` Angeles` after ` Los` ends up somewhere else entirely.

## 🔗 Where the angles meet

Linguistics (🔤) supplies the hypothesis, statistics (🎲) proves that training implements it as co-occurrence compression, geometry (📐) gives the yardstick and its caveats, neuroscience (🧠) shows brains use both local and distributed codes, and the critics (⚖️) remind us that "company" includes prejudice and that the neat analogies are partly an artefact of how they were tested.

## ✅ Check yourself

<details><summary>Why are "hot" and "cold" neighbours even though they mean opposite things?</summary>

They appear in the same contexts ("Summer in X is ___"), and the training signal only sees contexts.
</details>

<details><summary>Random pairs have cosine 0.165. What does that tell you about reading a similarity of 0.30?</summary>

Similarities should be compared with the baseline: 0.30 is only modestly above what unrelated words already share (anisotropy).
</details>

<details><summary>Why is the embedding implemented as a lookup and not a matrix multiplication?</summary>

Multiplying a one-hot vector by the table selects one row; copying that row directly gives the same result without 49,152 multiplications.
</details>

## 📚 References

1. 🔤 **paper** · Harris, Z. S. (1954). [Distributional Structure](https://doi.org/10.1080/00437956.1954.11659520). *Word.*
2. 🔤 **reference** · [Distributional semantics](https://en.wikipedia.org/wiki/Distributional_semantics), including Firth (1957), "A synopsis of linguistic theory 1930–1955".
3. 🏛️ **paper** · Mikolov, T. et al. (2013). [Efficient Estimation of Word Representations in Vector Space](https://arxiv.org/abs/1301.3781). word2vec.
4. 📐 **paper** · Mikolov, T., Yih, W., Zweig, G. (2013). [Linguistic Regularities in Continuous Space Word Representations](https://aclanthology.org/N13-1090/). *NAACL.* The analogy arithmetic.
5. 📐 **paper** · Ethayarajh, K. (2019). [How Contextual are Contextualized Word Representations?](https://arxiv.org/abs/1909.00512) *EMNLP.* Anisotropy.
6. 🎲 **paper** · Levy, O., Goldberg, Y. (2014). Neural Word Embedding as Implicit Matrix Factorization. *NeurIPS.*
7. 🎲 **paper** · Pennington, J., Socher, R., Manning, C. (2014). [GloVe: Global Vectors for Word Representation](https://aclanthology.org/D14-1162/). *EMNLP.*
8. 🧠 **paper** · Quian Quiroga, R. et al. (2005). [Invariant visual representation by single neurons in the human brain](https://doi.org/10.1038/nature03687). *Nature.*
9. 🧠 **paper** · Huth, A. G. et al. (2016). [Natural speech reveals the semantic maps that tile human cerebral cortex](https://doi.org/10.1038/nature17637). *Nature.*
10. 🧠 **reference** · [Semantic differential](https://en.wikipedia.org/wiki/Semantic_differential). Osgood, Suci, Tannenbaum (1957), *The Measurement of Meaning.*
11. 💻 **paper** · Press, O., Wolf, L. (2017). [Using the Output Embedding to Improve Language Models](https://arxiv.org/abs/1608.05859). *EACL.* Weight tying.
12. 🏛️ **paper** · Vaswani, A. et al. (2017). [Attention Is All You Need](https://arxiv.org/abs/1706.03762). *NeurIPS.* Sinusoidal positions.
13. 📐 **paper** · Su, J. et al. (2021). [RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864).
14. 🏛️ **paper** · Bengio, Y. et al. (2003). [A Neural Probabilistic Language Model](https://www.jmlr.org/papers/v3/bengio03a.html). *JMLR.*
15. ⚖️ **paper** · Bolukbasi, T. et al. (2016). [Man is to Computer Programmer as Woman is to Homemaker? Debiasing Word Embeddings](https://arxiv.org/abs/1607.06520). *NeurIPS.*
16. ⚖️ **paper** · Caliskan, A., Bryson, J., Narayanan, A. (2017). [Semantics derived automatically from language corpora contain human-like biases](https://doi.org/10.1126/science.aal4230). *Science.*
17. ⚖️ **paper** · Linzen, T. (2016). [Issues in evaluating semantic spaces using word analogies](https://aclanthology.org/W16-2503/). *RepEval workshop.*
18. 🗣️ **article** · Alammar, J. [The Illustrated Word2vec](https://jalammar.github.io/illustrated-word2vec/). A picture-first walkthrough.

<sub>[🔭 All angles](README.md) · [next: 3 Next-token prediction →](03-next-token-prediction.md)</sub>
