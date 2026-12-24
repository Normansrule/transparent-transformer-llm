<sub>[🔭 All angles](README.md) · lesson: [6 Pretraining](../stages/06_pretraining/) · math: [chapter 3](../math/03-softmax-and-cross-entropy.md) · try it: [angles explorer](https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/angles.html#prediction) · [← 2 Embeddings](02-embeddings.md) · [next: 4 Softmax and temperature →](04-softmax-and-temperature.md)</sub>

# 🔭 3 · Predicting the next token

> **In one sentence:** the model is trained to put as much probability as possible on the token that actually comes next, and that one number, the average of $`-\log p`$, is at the same time a likelihood, a file size in bits, a measure of surprise, and a predictor of how long *people* take to read a word.

```math
L(\theta) = -\frac{1}{N}\sum_{t=1}^{N} \log p_\theta\!\left(x_t \mid x_{<t}\right)
\qquad
p_\theta(x_1,\dots,x_N) = \prod_{t=1}^{N} p_\theta\!\left(x_t \mid x_{<t}\right)
```

| lens | the same idea, in one line |
|---|---|
| 🗣️ plain words | cover the next word, guess it, get nudged when wrong, repeat a million times |
| 🎲 probability | the chain rule makes this exact, and minimising the loss is maximum likelihood |
| 📡 information | loss in bits is a compressed file size: predicting *is* compressing |
| 🧠 brain and mind | human reading time grows with $`-\log p`$ of the word; brains predict too |
| 🔤 language | the cloze test; Chomsky's "colorless green ideas" objection and its answer |
| 💻 computing | one forward pass trains 64 predictions at once (teacher forcing) |
| ⚖️ the critics | "only autocomplete"; output probability leaks into reasoning; planning failures |
| 🔬 measured | 0.458 bits per token; beats a trigram model 3× and bz2 at compression |

## 🗣️ Plain words

Take a sentence from the training text, hide the next token, and ask the model for a probability for every one of the 768 possible tokens. If it gave the right token probability 0.9, the penalty is small ($`-\ln 0.9 = 0.105`$); if it gave 0.01, the penalty is large ($`-\ln 0.01 = 4.6`$). Average the penalties, compute which way to move every weight to make them smaller ([page 9](09-backpropagation.md)), take a small step ([page 8](08-gradient-descent.md)), repeat. To guess *"The climate of Moscow is cold and ___"* well, the model has to store facts about Moscow. Knowledge is a side effect of guessing well.

## 🎲 Probability and statistics

**The chain rule is exact.** Any probability distribution over sequences can be written as a product of next-token conditionals. Predicting one token at a time is a way of *factorising*, not a restriction on what can be modelled.

**Maximum likelihood.** Minimising $`L`$ is maximising the probability of the training text. Averaged over the true data distribution $`p`$, the loss splits into two terms:

```math
\mathbb{E}_{x\sim p}\big[-\log q_\theta(x)\big] = \underbrace{H(p)}_{\text{the data's own unpredictability}} + \underbrace{D_{\mathrm{KL}}(p \,\Vert\, q_\theta)}_{\ge 0,\ \text{what training can remove}}
```

So no model can go below the entropy of the text itself, and training is the same as pulling the model's distribution towards the data's in Kullback–Leibler (KL) divergence. This direction of KL is **mass-covering**: the model is punished heavily for giving near-zero probability to anything that does occur.

**Calibration.** The log loss is a *strictly proper scoring rule*: its expected value is minimised only by reporting your true beliefs. A model trained with it tends to be calibrated, meaning that when it says 90%, it is right about 90% of the time [1]. Measured here: average confidence 92.4%, accuracy 91.5%, expected calibration error 0.016 ([page 4](04-softmax-and-temperature.md)).

## 📡 Information theory

Shannon defined the **surprise** of an event with probability $`p`$ as $`-\log_2 p`$ bits [2]. His source coding theorem says no code can use fewer bits on average than the entropy, and arithmetic coding gets within about two bits of $`-\log_2 p(\text{whole message})`$. So a model with loss $`L`$ nats per token can compress text to

```math
\frac{L}{\ln 2}\ \text{bits per token}, \qquad \text{perplexity} = e^{L} = 2^{L/\ln 2}
```

Prediction and compression are the same problem; Delétang and colleagues showed large language models compress images and audio better than PNG and FLAC [3].

**The ladder of context**, measured on the same 2,336 held-out tokens. Each rung lets the predictor see more of the past:

| predictor | context used | bits per token |
|---|---|--:|
| uniform guess | none | 9.58 |
| unigram (word counts) | none, but knows frequencies | 6.95 |
| bigram | 1 previous token | 2.24 |
| trigram | 2 previous tokens | 1.38 |
| **this transformer** | up to 63 previous tokens | **0.458** |

Shannon himself built the first rungs of this ladder in 1948, generating text from letter and word n-gram statistics [2]. In 1951 he had people guess the next letter of English text and estimated roughly 0.6 to 1.3 bits per letter [4].

**As a file compressor**, in bits per character on the same held-out text, each given the training text first so the comparison is fair:

| compressor | bits per character |
|---|--:|
| zlib (DEFLATE, the algorithm in .zip and .png) | 0.545 |
| lzma (.xz, .7z) | 0.273 |
| bz2 | 0.164 |
| **this model**, through arithmetic coding | **0.116** |

**The honest caveat: description length.** The model file is 575,074 bytes; the whole corpus is 187,655 bytes. Under the minimum description length principle you must also pay for the decoder, and then the model loses badly. The compression view of language models is fair only when the data is far larger than the model, the regime of large models trained on trillions of tokens [3].

## 🧠 Brain and mind

- **Surprisal theory.** Psycholinguists found that the time people spend reading a word grows with its surprisal $`-\log p(\text{word}\mid\text{context})`$, and that the relationship is logarithmic over a wide range of probabilities [5, 6, 7]. The model's training loss is, quite literally, a model of human reading difficulty.
- **Brains predict.** Predictive coding theories hold that the cortex constantly predicts its input and passes on mainly the errors [8, 9]. Recordings while people listen to stories show that next-word predictions from language models explain activity in language areas, and that the brain shows signs of prediction before a word is heard [10, 11, 12].
- **Data efficiency.** A child has heard fewer than about 100 million words by age 13; large models are trained on trillions of tokens, tens of thousands of times more. The BabyLM challenge asks how far models get with a child-sized budget [13]. Brains clearly predict, but they also learn from far less text, plus vision, touch and action.

## 🔤 Language

- **The cloze test** (Taylor, 1953) measures how readable a passage is by deleting every n-th word and asking people to fill the gaps [14]. Next-token prediction is a cloze test with only the left context.
- **Chomsky's objection** (1957): *"Colorless green ideas sleep furiously"* is grammatical but has never occurred; a statistical model, he argued, would treat it as equally "remote" from English as the same words reversed. Probability, he concluded, cannot capture grammar [15]. Pereira answered in 2000: a simple smoothed statistical model gives the grammatical order a probability about 200,000 times higher than the same words reversed [16]. Smoothing, and now neural models, assign sensible probabilities to sentences never seen before.

## 💻 Computing and hardware

**Teacher forcing.** Because of the causal mask ([page 5](05-attention.md)), one forward pass over a window of 64 tokens produces 64 next-token predictions, each seeing only its own past. One window is 64 training examples for the price of one pass, which is a big reason transformers train faster than recurrent networks, which must step through time. **Generation** is the opposite: one token at a time, each needing a pass ([page 11](11-sampling.md)).

The loss is computed with the **log-sum-exp** trick ($`\log\sum e^{z} = m + \log\sum e^{z-m}`$, $`m = \max z`$) so that no exponential overflows ([math §3.3](../math/03-softmax-and-cross-entropy.md)).

## 🏛️ History

| year | step |
|:-:|---|
| 1913 | Andrey Markov counts vowel–consonant transitions in Pushkin's *Eugene Onegin*: the first "language model" |
| 1948–51 | Shannon: entropy, n-gram text generation, and human next-letter guessing [2, 4] |
| 1970s–2000s | n-gram models power speech recognition and translation |
| 2003 | Bengio and colleagues: a neural network predicts the next word from learned word vectors [17] |
| 2018–20 | GPT, GPT-2, GPT-3: next-token prediction at scale with transformers [18] |

## ⚖️ The critics

- **"Stochastic parrots."** Bender, Gebru and colleagues argued that systems trained only to predict text stitch together forms without reference to meaning, and warned about costs and harms of scale [19]. Bender and Koller's "octopus test" argues that form alone cannot teach meaning [20].
- **Embers of autoregression.** McCoy and colleagues showed that a model's accuracy on a task depends on how probable the *output text* is: for example, decoding a shift cipher is far easier with the shift that is common online (13) than with others [21].
- **Planning.** Bachmann and Nagarajan built tasks where teacher-forced next-token training fails to learn a plan that a model could represent [22].
- **The other side.** Predicting text well requires modelling whatever produced it. A model trained only on Othello move sequences learned an internal representation of the board [23], and Piantadosi argues large models are serious theories of language [24]. Mahowald and colleagues separate the question: models can be excellent at *formal* linguistic competence while still weak at *functional* competence such as reasoning [25].

## 🔬 Measured on this model

| quantity | value |
|---|---|
| held-out tokens scored | 2,336 (9,213 characters), each with at least 32 tokens of context |
| loss | 0.317 nats = **0.458 bits per token** = **0.116 bits per character** |
| perplexity | 1.37 |
| top-1 accuracy | 91.5% |
| average confidence / calibration error | 92.4% / 0.016 |
| model file / whole corpus | 575,074 / 187,655 bytes |

These numbers are low because the corpus is small and repetitive by design; they are not comparable with numbers for models trained on the open web.

## 🧩 Misconceptions

- **"It looks the answer up in its training data."** No text is stored, only 153,344 numbers. But on a small, repetitive corpus the model reproduces many training sentences word for word ([page 11](11-sampling.md)): memorisation is a measurable degree, not a yes-or-no.
- **"Lower loss means smarter."** Loss is relative to the text's own entropy $`H(p)`$. Repetitive text gives a low loss to any decent model.
- **"Perplexity 1.37 means it chooses between 1.37 words."** It is the geometric-mean branching factor: as uncertain as a fair choice among 1.37 options, on average.

## 🔗 Where the angles meet

Probability (🎲) says the loss is the likelihood; information theory (📡) says the same number is a code length; psycholinguistics (🧠) says the same number predicts human reading time; computing (💻) explains why it can be trained in parallel. The critics (⚖️) and their opponents agree on the facts above and disagree about what follows from them: whether a perfect predictor of text must understand the world that wrote it.

## ✅ Check yourself

<details><summary>Why can no model's average loss go below the entropy of the data?</summary>

Expected loss = $`H(p) + D_{\mathrm{KL}}(p\Vert q)`$ and the KL term is never negative.
</details>

<details><summary>The model scores 0.458 bits per token and there are 3.98 characters per token. Roughly how many bits per character?</summary>

$`0.458 / 3.98 \approx 0.115`$. (The measured 0.116 uses the exact characters of the scored tokens.)
</details>

<details><summary>Why does the compressor comparison favour the model unfairly, and when does that stop mattering?</summary>

The model's own size (575 KB) is not counted. It stops mattering when the data is much larger than the model.
</details>

## 📚 References

1. 🎲 **paper** · Kadavath, S. et al. (2022). [Language Models (Mostly) Know What They Know](https://arxiv.org/abs/2207.05221). Calibration of large language models.
2. 📡 **paper** · Shannon, C. E. (1948). [A Mathematical Theory of Communication](https://people.math.harvard.edu/~ctm/home/text/others/shannon/entropy/entropy.pdf). *Bell System Technical Journal.*
3. 📡 **paper** · Delétang, G. et al. (2024). [Language Modeling Is Compression](https://arxiv.org/abs/2309.10668). *ICLR.*
4. 📡 **paper** · Shannon, C. E. (1951). [Prediction and Entropy of Printed English](https://doi.org/10.1002/j.1538-7305.1951.tb01366.x). *Bell System Technical Journal.*
5. 🧠 **paper** · Hale, J. (2001). [A Probabilistic Earley Parser as a Psycholinguistic Model](https://aclanthology.org/N01-1021/). *NAACL.* Surprisal theory.
6. 🧠 **paper** · Levy, R. (2008). [Expectation-based syntactic comprehension](https://doi.org/10.1016/j.cognition.2007.05.006). *Cognition.*
7. 🧠 **paper** · Smith, N. J., Levy, R. (2013). [The effect of word predictability on reading time is logarithmic](https://doi.org/10.1016/j.cognition.2013.02.013). *Cognition.*
8. 🧠 **paper** · Rao, R. P. N., Ballard, D. H. (1999). [Predictive coding in the visual cortex](https://doi.org/10.1038/4580). *Nature Neuroscience.*
9. 🧠 **paper** · Friston, K. (2010). [The free-energy principle: a unified brain theory?](https://doi.org/10.1038/nrn2787) *Nature Reviews Neuroscience.*
10. 🧠 **paper** · Schrimpf, M. et al. (2021). [The neural architecture of language: Integrative modeling converges on predictive processing](https://doi.org/10.1073/pnas.2105646118). *PNAS.*
11. 🧠 **paper** · Goldstein, A. et al. (2022). [Shared computational principles for language processing in humans and deep language models](https://doi.org/10.1038/s41593-022-01026-4). *Nature Neuroscience.*
12. 🧠 **paper** · Caucheteux, C., King, J.-R. (2022). [Brains and algorithms partially converge in natural language processing](https://doi.org/10.1038/s42003-022-03036-1). *Communications Biology.*
13. 🧠 **paper** · Warstadt, A. et al. (2023). [Findings of the BabyLM Challenge](https://aclanthology.org/2023.conll-babylm.1/). *CoNLL.*
14. 🔤 **reference** · [Cloze test](https://en.wikipedia.org/wiki/Cloze_test). Taylor, W. L. (1953), *Journalism Quarterly.*
15. 🔤 **reference** · [Colorless green ideas sleep furiously](https://en.wikipedia.org/wiki/Colorless_green_ideas_sleep_furiously). Chomsky, N. (1957), *Syntactic Structures.*
16. 🔤 **paper** · Pereira, F. (2000). [Formal grammar and information theory: together again?](https://doi.org/10.1098/rsta.2000.0587) *Philosophical Transactions of the Royal Society A.*
17. 🏛️ **paper** · Bengio, Y. et al. (2003). [A Neural Probabilistic Language Model](https://www.jmlr.org/papers/v3/bengio03a.html). *JMLR.*
18. 🏛️ **paper** · Brown, T. et al. (2020). [Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165). GPT-3.
19. ⚖️ **paper** · Bender, E. M., Gebru, T. et al. (2021). [On the Dangers of Stochastic Parrots: Can Language Models Be Too Big?](https://doi.org/10.1145/3442188.3445922) *FAccT.*
20. ⚖️ **paper** · Bender, E. M., Koller, A. (2020). [Climbing towards NLU: On Meaning, Form, and Understanding in the Age of Data](https://aclanthology.org/2020.acl-main.463/). *ACL.*
21. ⚖️ **paper** · McCoy, R. T. et al. (2023). [Embers of Autoregression: Understanding Large Language Models Through the Problem They are Trained to Solve](https://arxiv.org/abs/2309.13638).
22. ⚖️ **paper** · Bachmann, G., Nagarajan, V. (2024). [The Pitfalls of Next-Token Prediction](https://arxiv.org/abs/2403.06963). *ICML.*
23. ⚖️ **paper** · Li, K. et al. (2023). [Emergent World Representations: Exploring a Sequence Model Trained on a Synthetic Task](https://arxiv.org/abs/2210.13382). *ICLR.* Othello-GPT.
24. 🔤 **paper** · Piantadosi, S. (2024). [Modern language models refute Chomsky's approach to language](https://lingbuzz.net/lingbuzz/007180).
25. ⚖️ **paper** · Mahowald, K. et al. (2024). [Dissociating language and thought in large language models](https://arxiv.org/abs/2301.06627). *Trends in Cognitive Sciences.*
26. 🗣️ **video** · Karpathy, A. (2023). [Let's build GPT: from scratch, in code, spelled out](https://www.youtube.com/watch?v=kCc8FmEb1nY).

<sub>[🔭 All angles](README.md) · [next: 4 Softmax and temperature →](04-softmax-and-temperature.md)</sub>
