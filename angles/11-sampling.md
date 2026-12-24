<sub>[🔭 All angles](README.md) · lessons: [9 Sampling](../stages/09_sampling/), [10 Output](../stages/10_output/) · math: [§3.7](../math/03-softmax-and-cross-entropy.md) · try it: [softmax lab](https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/math.html#softmax), [angles explorer](https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/angles.html#sampling) · [← 10 Alignment](10-alignment.md) · [next: 12 Scale →](12-scale.md)</sub>

# 🔭 11 · Sampling: turning probabilities into text

> **In one sentence:** to write, the model repeatedly draws one token from its predicted distribution, and how it draws (greedy, temperature, top-k, top-p) is a search problem, a statistical trade-off between the reliable head and the unreliable tail, a physics-style annealing schedule, and the dial between copying and inventing.

```math
p_T(i) \propto \exp(z_i / T)\ \cdot\ \mathbb{1}\big[i \in \mathcal{K}\big],
\qquad
\mathcal{K} = \text{top-}k \ \cap\ \text{smallest set with } \textstyle\sum_{i\in\mathcal{K}} p_i \ge p_{\text{top}}
```

| lens | the same idea, in one line |
|---|---|
| 🗣️ plain words | roll a loaded die for each next token; temperature and cut-offs change how loaded it is |
| 💻 search | greedy and beam search look for the most likely text, which is often bad text |
| 🎲 statistics | truncation throws away the tail the model estimates worst |
| 📡 information | human text is *typical*, not maximally probable |
| ⚛️ physics | temperature again: greedy is freezing, high $`T`$ is boiling |
| 🧠 creativity | novelty versus copying; the model reproduces training sentences |
| 💻 hardware | one forward pass per token; speculative decoding speeds it up exactly |
| ⚖️ the critics | a calibrated model must sometimes state falsehoods |
| 🔬 measured | 67% of greedy and $`T=0.7`$ sentences are verbatim training sentences; 50% at $`T = 1.5`$ |

## 🗣️ Plain words

The model gives a probability for every possible next token. **Greedy** decoding always takes the top one. **Sampling** rolls a die weighted by the probabilities. **Temperature** makes the die more or less lopsided ([page 4](04-softmax-and-temperature.md)). **Top-k** keeps only the $`k`$ most likely tokens; **top-p** keeps the smallest set whose probabilities add up to $`p`$. Append the chosen token, run the model again, repeat until it emits the end token.

## 💻 Search: the most likely text is not the best text

Finding the single most probable sequence is a search problem; **beam search** keeps the $`b`$ best partial sequences at each step. For translation it works well. For open-ended writing, Holtzman and colleagues showed it produces bland, repetitive loops: human-written text is *not* the most probable text under a model [1]. Meister and colleagues asked why beam search works at all and found it implicitly prefers text with evenly spread surprisal [2], which leads to the next lens.

## 📡 Information: typicality

Shannon's **typical set**: for a long sequence from a source with entropy $`H`$ per symbol, almost all the probability sits on sequences whose average surprisal is close to $`H`$, not on the single most probable sequence. Human text behaves like a typical sequence: its words are about as surprising as the model expects, on average. **Locally typical sampling** keeps tokens whose surprisal is close to the current entropy, discarding both the too-surprising *and* the too-predictable [3]. Greedy decoding does the opposite: it picks the least surprising token every time, producing atypically predictable text.

## 🎲 Statistics: why cut off the tail

A model's probabilities for the thousands of unlikely tokens are each tiny but add up; and they are the probabilities it estimated *worst*, because it saw those continuations least. Hewitt, Manning and Liang describe truncation as **desmoothing**: the model spreads a little probability everywhere as insurance (the mass-covering loss of [page 3](03-next-token-prediction.md)), and truncation removes that insurance before sampling [4]. Top-k uses a fixed count [5]; top-p adapts to how confident the model is [1]; min-p keeps tokens above a fraction of the top token's probability [6].

## ⚛️ Physics: annealing

Temperature here is the same temperature as in [page 4](04-softmax-and-temperature.md). $`T \to 0`$ freezes the system into its lowest-energy state (greedy); raising $`T`$ lets it explore higher-energy states. **Simulated annealing** starts hot and cools slowly to find good solutions without getting stuck [7]. Generation usually keeps one fixed temperature, but the analogy explains the vocabulary.

## 🧠 Creativity: copying versus inventing

Psychologists often define creativity as producing something both **novel** and **appropriate**. Sampling exposes both sides of that trade-off. McCoy and colleagues built RAVEN to measure how much generated text is copied from training data: models produce many new combinations but also copy long passages, especially at low temperature [8]. Carlini and colleagues extracted verbatim training data, including personal information, from GPT-2 [9].

Measured here, completing three prompts eight times each with no truncation, a sentence counts as **verbatim** if it appears word for word in the training text:

| temperature | verbatim training sentences | distinct word pairs |
|:-:|--:|--:|
| 0 (greedy) | 67% | 0.12 |
| 0.7 | 67% | 0.31 |
| 1.0 | 67% | 0.37 |
| 1.5 | 50% | 0.48 |

| temperature | five completions of "The climate of" (✓ = in the training text) |
|:-:|---|
| 0 | ✓ San Francisco is cool and foggy (all five identical) |
| 0.7 | ✓ Beijing is dry and windy · ✓ Dubai is hot and dry · ✓ Mexico City is mild and dry · ✓ San Francisco is cool and foggy · ✓ Seattle is cloudy and rainy |
| 1.5 | ✓ Berlin is cool and cloudy · ✓ Beijing is dry and windy · ✓ Honolulu is warm and breezy · ✗ **Tell me the weather in Beijing** · ✓ Los Angeles is sunny and warm |

A small model on a small, repetitive corpus memorises heavily. Temperature buys variety first by choosing *among* memorised sentences, and only at high temperature by inventing, where the inventions start to break.

## 💻 Hardware

Generation is sequential: each token needs a forward pass that depends on all previous tokens, so it cannot be parallelised across time the way training can ([page 3](03-next-token-prediction.md)). The **KV cache** stores past keys and values so each step only processes the new token ([page 5](05-attention.md)). **Speculative decoding** lets a small model draft several tokens and the big model check them in one pass, with an acceptance rule that provably leaves the output distribution unchanged [10].

## ⚖️ The critics: hallucination is built in

Kalai and Vempala proved that a language model that is **calibrated** must generate false statements at some rate about facts that appear rarely in its training data, such as arbitrary one-off facts [11]: if it never produced uncertain continuations it would not be calibrated. Sampling is where that rate turns into actual false sentences. Lowering the temperature reduces but does not remove it, and makes text repetitive. Tools and retrieval ([lesson 11, the harness](../stages/11_harness/)) attack the cause instead.

## 🏛️ History

| year | step |
|:-:|---|
| 1948 | Shannon samples text from n-gram statistics |
| 1970s– | beam search in speech recognition and translation |
| 1983 | simulated annealing [7] |
| 2018 | top-k sampling for story generation [5] |
| 2019–20 | nucleus (top-p) sampling and the "degeneration" of beam search [1] |
| 2022–24 | typical sampling [3], truncation as desmoothing [4], speculative decoding [10], min-p [6] |

## 🔬 Measured on this model

See the tables above (no truncation was used, to isolate temperature). The defaults in `sampling.py` are temperature 0.8, top-k 20, top-p 0.95.

## 🧩 Misconceptions

- **"Greedy decoding gives the most likely answer."** It gives a sequence of locally most likely tokens; the most likely *sequence* can be different.
- **"Temperature 0 makes the model deterministic and therefore correct."** Deterministic, yes. Correct, no: it repeats its single best guess, right or wrong.
- **"The model chooses its words."** The model outputs a distribution; a few lines of ordinary code ([`sampling.py`](../transparent_transformer/sampling.py)) choose.

## 🔗 Where the angles meet

Search (💻) and information theory (📡) together explain why the most probable text reads badly; statistics (🎲) explains why the tail should be cut; physics (⚛️) supplies the temperature dial; and the creativity lens (🧠) and the critics (⚖️) show the two failure modes at either end of that dial: copying at low temperature, inventing falsehoods at high temperature.

## ✅ Check yourself

<details><summary>Why can greedy decoding miss the most probable sentence?</summary>

A slightly less likely first token can lead to much more likely continuations; greedy never looks ahead.
</details>

<details><summary>Top-k with k = 20 or top-p with p = 0.95: which adapts to the model's confidence?</summary>

Top-p. When the model is sure, a single token may already reach 95%; when it is unsure, many tokens are kept.
</details>

<details><summary>Why did higher temperature reduce verbatim copying here?</summary>

It flattens the distribution, so the sampler leaves the memorised path more often, sometimes producing new combinations, sometimes broken ones.
</details>

## 📚 References

1. 💻 **paper** · Holtzman, A. et al. (2020). [The Curious Case of Neural Text Degeneration](https://arxiv.org/abs/1904.09751). *ICLR.* Nucleus (top-p) sampling.
2. 💻 **paper** · Meister, C., Cotterell, R., Vieira, T. (2020). [If beam search is the answer, what was the question?](https://arxiv.org/abs/2010.02650) *EMNLP.*
3. 📡 **paper** · Meister, C. et al. (2023). [Locally Typical Sampling](https://arxiv.org/abs/2202.00666). *TACL.*
4. 🎲 **paper** · Hewitt, J., Manning, C. D., Liang, P. (2022). [Truncation Sampling as Language Model Desmoothing](https://arxiv.org/abs/2210.15191). *Findings of EMNLP.*
5. 🏛️ **paper** · Fan, A., Lewis, M., Dauphin, Y. (2018). [Hierarchical Neural Story Generation](https://arxiv.org/abs/1805.04833). *ACL.* Top-k sampling.
6. 🎲 **paper** · Nguyen, M. et al. (2024). [Turning Up the Heat: Min-p Sampling for Creative and Coherent LLM Outputs](https://arxiv.org/abs/2407.01082).
7. ⚛️ **paper** · Kirkpatrick, S., Gelatt, C. D., Vecchi, M. P. (1983). [Optimization by Simulated Annealing](https://doi.org/10.1126/science.220.4598.671). *Science.*
8. 🧠 **paper** · McCoy, R. T. et al. (2023). [How Much Do Language Models Copy From Their Training Data? Evaluating Linguistic Novelty in Text Generation Using RAVEN](https://arxiv.org/abs/2111.09509). *TACL.*
9. ⚖️ **paper** · Carlini, N. et al. (2021). [Extracting Training Data from Large Language Models](https://arxiv.org/abs/2012.07805). *USENIX Security.*
10. 💻 **paper** · Leviathan, Y., Kalman, M., Matias, Y. (2023). [Fast Inference from Transformers via Speculative Decoding](https://arxiv.org/abs/2211.17192). *ICML.*
11. ⚖️ **paper** · Kalai, A. T., Vempala, S. S. (2024). [Calibrated Language Models Must Hallucinate](https://arxiv.org/abs/2311.14648). *STOC.*

<sub>[🔭 All angles](README.md) · [next: 12 Scale →](12-scale.md)</sub>
