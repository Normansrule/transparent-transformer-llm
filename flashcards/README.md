# 📇 Flashcards

<a href="https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/flashcards.html"><img src="../assets/flashcards.svg" width="100%" alt="A flashcard flipping from question to answer"></a>

**292 cards in 19 decks.** Three ways to study them:

| | how | best for |
|---|---|---|
| 🃏 | **[the flip-card page](https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/flashcards.html)**: flip, grade yourself, it remembers what you know | real studying, on any device |
| 👇 | **right here**: click a question to reveal its answer | quick review on GitHub |
| 🗂️ | **Anki**: import a file from [`anki/`](anki/) (File → Import) | spaced repetition over weeks |

| deck | cards | study |
|---|:-:|:-:|
| 🔟 [the ten stages](#the-ten-stages) | 15 | [flip](https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/flashcards.html#the-ten-stages) |
| 🏋️ [training](#training) | 30 | [flip](https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/flashcards.html#training) |
| 🧰 [harness](#harness) | 12 | [flip](https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/flashcards.html#harness) |
| 🧠 [perceptron and parameters](#perceptron-and-parameters) | 15 | [flip](https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/flashcards.html#perceptron-and-parameters) |
| ❓ [what is AI](#what-is-ai) | 8 | [flip](https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/flashcards.html#what-is-ai) |
| 🤖 [agents](#agents) | 14 | [flip](https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/flashcards.html#agents) |
| 💻 [coding agents](#coding-agents) | 12 | [flip](https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/flashcards.html#coding-agents) |
| 📜 [history](#history) | 12 | [flip](https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/flashcards.html#history) |
| 🌌 [minds and machines](#minds-and-machines) | 11 | [flip](https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/flashcards.html#minds-and-machines) |
| 🏢 [AI at work](#ai-at-work) | 5 | [flip](https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/flashcards.html#ai-at-work) |
| 🚀 [beyond the transformer](#beyond-the-transformer) | 12 | [flip](https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/flashcards.html#beyond-the-transformer) |
| ⚖️ [claude and chatgpt](#claude-and-chatgpt) | 10 | [flip](https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/flashcards.html#claude-and-chatgpt) |
| 🔬 [looking inside](#looking-inside) | 9 | [flip](https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/flashcards.html#looking-inside) |
| 📐 [the math](#the-math) | 23 | [flip](https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/flashcards.html#the-math) |
| 🔭 [many angles](#many-angles) | 30 | [flip](https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/flashcards.html#many-angles) |
| 🧊 [in 3D](#in-3d) | 8 | [flip](https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/flashcards.html#in-3d) |
| 🔧 [tool use](#tool-use) | 9 | [flip](https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/flashcards.html#tool-use) |
| 📚 [textbooks](#textbooks) | 6 | [flip](https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/flashcards.html#textbooks) |
| 📈 [scale it up](#scale-it-up) | 51 | [flip](https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/flashcards.html#scale-it-up) |

<a id="the-ten-stages"></a>

## 🔟 the ten stages

<details><summary><b>What does the computer actually receive when you type a prompt?</b></summary>

> A row of bytes: whole numbers from 0 to 255, one per plain-English character. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/tree/main/stages/01_input/">learn more</a></sub>

</details>

<details><summary><b>What is a token?</b></summary>

> A piece of text (often a word or part of one) with its own id number. The model reads and writes tokens, never letters. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/tree/main/stages/02_tokenizer/">learn more</a></sub>

</details>

<details><summary><b>How does Byte Pair Encoding (BPE) build its vocabulary?</b></summary>

> Start from the 256 bytes, then repeatedly glue together the most frequent pair of neighbouring tokens in the training text. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/tree/main/stages/02_tokenizer/">learn more</a></sub>

</details>

<details><summary><b>Why is 'weather' one token but 'xylophone' eight?</b></summary>

> Merges are learned by frequency. Common strings earn their own token; rare ones are spelled from small pieces. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/tree/main/stages/02_tokenizer/">learn more</a></sub>

</details>

<details><summary><b>What is an embedding, mechanically?</b></summary>

> A table lookup: token id 559 selects row 559 of a learned table, giving a vector of 64 numbers. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/tree/main/stages/03_embedding/">learn more</a></sub>

</details>

<details><summary><b>Why is a position vector added to each token vector?</b></summary>

> Attention sees all tokens at once, like a bag. Without positions, 'dog bites man' and 'man bites dog' would look the same. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/tree/main/stages/03_embedding/">learn more</a></sub>

</details>

<details><summary><b>What is the residual stream?</b></summary>

> The shared channel of token vectors flowing through the transformer. Every block reads it and ADDS its result; nothing overwrites it. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/tree/main/stages/04_transformer/">learn more</a></sub>

</details>

<details><summary><b>What are the two halves of a transformer block?</b></summary>

> Attention (tokens exchange information) and a Multi-Layer Perceptron, MLP (each token is processed on its own). &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/tree/main/stages/04_transformer/">learn more</a></sub>

</details>

<details><summary><b>What are logits?</b></summary>

> Raw scores, one per vocabulary token, for what comes next. Softmax turns them into probabilities. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/tree/main/stages/04_transformer/">learn more</a></sub>

</details>

<details><summary><b>In attention, what are the query, key and value?</b></summary>

> Query: what this token is looking for. Key: what each token contains. Value: what a token hands over when chosen. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/tree/main/stages/05_attention_closeup/">learn more</a></sub>

</details>

<details><summary><b>What is the causal mask?</b></summary>

> The rule that a token may only attend to tokens before it, because during generation the future does not exist yet. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/tree/main/stages/05_attention_closeup/">learn more</a></sub>

</details>

<details><summary><b>What does the temperature knob do?</b></summary>

> Divides the logits before softmax. Low: the favourite nearly always wins. High: unlikely tokens get a chance. Zero: always the top token. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/tree/main/stages/09_sampling/">learn more</a></sub>

</details>

<details><summary><b>How many forward passes does a 16-token answer take?</b></summary>

> About 17: one per generated token plus the one that produces the end token. Each pass runs the whole model. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/tree/main/stages/10_output/">learn more</a></sub>

</details>

<details><summary><b>How does generation know when to stop?</b></summary>

> The model predicts a special <|end|> token, which it learned during alignment. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/tree/main/stages/10_output/">learn more</a></sub>

</details>

<details><summary><b>What is the logit lens?</b></summary>

> Reading a prediction off the residual stream after each layer, not just the last. It shows the answer forming layer by layer. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/tree/main/stages/04_transformer/">learn more</a></sub>

</details>

<p align="right"><a href="https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/flashcards.html#the-ten-stages">study this deck with flip cards →</a></p>

<a id="training"></a>

## 🏋️ training

<details><summary><b>What is pretraining?</b></summary>

> Learning by predicting the next token in real text. No labels are needed: the text is its own answer key. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/tree/main/stages/06_pretraining/">learn more</a></sub>

</details>

<details><summary><b>What is the loss?</b></summary>

> One number saying how wrong a prediction was: minus the log of the probability given to the correct token. Training pushes it down. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/tree/main/stages/06_pretraining/">learn more</a></sub>

</details>

<details><summary><b>What loss does pure guessing over 768 tokens give?</b></summary>

> ln(768) ≈ 6.64. Training starts there. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/tree/main/stages/06_pretraining/">learn more</a></sub>

</details>

<details><summary><b>What is overfitting?</b></summary>

> Training loss keeps falling while loss on unseen text rises: the model memorises instead of learning. Here, 3,000 steps overfit; 1,500 did not. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/tree/main/stages/06_pretraining/">learn more</a></sub>

</details>

<details><summary><b>What is a gradient?</b></summary>

> For one weight: how much the loss would change if that weight grew a little. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/tree/main/stages/07_backpropagation/">learn more</a></sub>

</details>

<details><summary><b>Why use backpropagation instead of wiggling each weight?</b></summary>

> Both give the same numbers, but one backward pass gives every gradient at once; wiggling needs two forward passes per weight. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/tree/main/stages/07_backpropagation/">learn more</a></sub>

</details>

<details><summary><b>What is the update rule?</b></summary>

> w = w − learning_rate × dLoss/dw, for every weight, every step. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/tree/main/stages/07_backpropagation/">learn more</a></sub>

</details>

<details><summary><b>What is a base model?</b></summary>

> A model after pretraining only. It continues documents; it does not answer questions. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/tree/main/stages/08_alignment/">learn more</a></sub>

</details>

<details><summary><b>What is Supervised Fine-Tuning (SFT)?</b></summary>

> Training on example conversations, with the loss counted only on the answer tokens. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/tree/main/stages/08_alignment/">learn more</a></sub>

</details>

<details><summary><b>What is the loss mask for?</b></summary>

> It grades the reply and ignores the prompt, so the model learns to write answers, not to write questions. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/tree/main/stages/08_alignment/">learn more</a></sub>

</details>

<details><summary><b>What is Direct Preference Optimization (DPO)?</b></summary>

> Training on pairs of answers so the preferred one becomes more likely than it was, relative to a frozen reference copy. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/tree/main/stages/08_alignment/">learn more</a></sub>

</details>

<details><summary><b>What are the three H's of alignment?</b></summary>

> Helpful, honest, harmless. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/tree/main/stages/08_alignment/">learn more</a></sub>

</details>

<details><summary><b>What is over-refusal?</b></summary>

> Refusing safe questions that merely sound alarming. A safety model that refuses everything is useless. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/tree/main/stages/08_alignment/">learn more</a></sub>

</details>

<details><summary><b>What changes between the base model and the aligned model?</b></summary>

> Only the weight values. The architecture, tokenizer and code are identical. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/tree/main/stages/08_alignment/">learn more</a></sub>

</details>

<details><summary><b>What is distillation?</b></summary>

> Training a student model to reproduce the verified outputs of a stronger teacher system. Here the teacher was the harness plus model, and the student the bare model. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/tree/main/stages/08_alignment/">learn more</a></sub>

</details>

<details><summary><b>What is catastrophic forgetting, and how does replay help?</b></summary>

> Fine-tuning on new data can erase old skills. Replay mixes old training examples into every batch, but only protects what it replays. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/tree/main/stages/08_alignment/">learn more</a></sub>

</details>

<details><summary><b>Why did distillation wash out honesty, and what fixed it?</b></summary>

> Honesty had been sharpened by preference training, which the replayed data did not contain (30% → 7%). Re-running preference training afterwards restored it to 27%. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/tree/main/stages/08_alignment/">learn more</a></sub>

</details>

<details><summary><b>What is a reward model?</b></summary>

> A scorer that reads a prompt and an answer and returns one number, trained on chosen-versus-rejected pairs. The core of RLHF. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/tree/main/stages/08_alignment/">learn more</a></sub>

</details>

<details><summary><b>What is the Bradley–Terry loss?</b></summary>

> −log sigmoid(reward(chosen) − reward(rejected)): it pushes the preferred answer's score above the other's. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/tree/main/stages/08_alignment/">learn more</a></sub>

</details>

<details><summary><b>What is best-of-N?</b></summary>

> Sample N answers and keep the one the reward model scores highest: spending compute at answer time. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/tree/main/stages/08_alignment/">learn more</a></sub>

</details>

<details><summary><b>What is reward hacking?</b></summary>

> Optimising against a reward model finds its blind spots. Here a model more accurate on climate pairs chose worse answers overall (refusals 80% → 73%). &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/tree/main/stages/08_alignment/">learn more</a></sub>

</details>

<details><summary><b>What is REINFORCE with a baseline?</b></summary>

> loss = −(reward − average reward) × log p(answer): answers that beat the batch average become more likely, worse ones less likely. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/tree/main/stages/08_alignment/">learn more</a></sub>

</details>

<details><summary><b>What does the KL penalty in RLHF do?</b></summary>

> It subtracts β × (log p_model − log p_original) from each reward, a leash that makes drifting away from the original model costly. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/tree/main/stages/08_alignment/">learn more</a></sub>

</details>

<details><summary><b>What happened in stage 8g without the leash?</b></summary>

> Clear sentences fell from 90% to 83% (87% with the leash), while the reward model's noisy score rose in both runs: optimising a proxy, not the goal. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/tree/main/stages/08_alignment/">learn more</a></sub>

</details>

<details><summary><b>In the classic 2-2-1 example (inputs 0.35 and 0.7, target 0.5), the output is 0.665. What is the output delta?</b></summary>

> out × (1 − out) × (target − out) = 0.665 × 0.335 × (−0.165) ≈ −0.0368. It says how much the loss changes when the output unit's input sum changes. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/stages/07_backpropagation/README.md">learn more</a></sub>

</details>

<details><summary><b>How is a hidden unit's delta computed from the output delta?</b></summary>

> Send the output delta back along the weight that connects them, then multiply by the hidden unit's sigmoid slope: delta_h = h × (1 − h) × w × delta_out. That is the chain rule for one layer. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/stages/07_backpropagation/README.md">learn more</a></sub>

</details>

<details><summary><b>What does TensorFlow's GradientTape do?</b></summary>

> It records every operation of the forward pass. tape.gradient(loss, variables) then plays the record backwards, applying the chain rule at each step: reverse-mode automatic differentiation. Stage 7's 60-line Tape does the same and matches TensorFlow to about 1e-15. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/stages/07_backpropagation/README.md">learn more</a></sub>

</details>

<details><summary><b>What are a tensor's rank, shape and dtype? Give one from the lesson model.</b></summary>

> Rank: number of dimensions. Shape: size along each. Dtype: kind of number. The attention weights for one sentence of 8 tokens are rank 4, shape (1, 4 heads, 8, 8), float64. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/stages/07_backpropagation/README.md">learn more</a></sub>

</details>

<details><summary><b>Why does every gradient have the same shape as its weight?</b></summary>

> Because there is one gradient number per weight: how much the loss changes if that one weight grows a little. The token table is (768, 64), and so is its gradient. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/stages/07_backpropagation/README.md">learn more</a></sub>

</details>

<details><summary><b>IBM's argument for backpropagation: how many forward passes would testing a million weights one at a time need, against backpropagation?</b></summary>

> About 1,000,001 forward passes, one per weight plus the original. Backpropagation needs one forward pass and one backward pass for all of them. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/stages/07_backpropagation/README.md">learn more</a></sub>

</details>

<p align="right"><a href="https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/flashcards.html#training">study this deck with flip cards →</a></p>

<a id="harness"></a>

## 🧰 harness

<details><summary><b>Agent = ? + ?</b></summary>

> Harness + model. The harness is ordinary code; the model only predicts the next token. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/tree/main/stages/11_harness/">learn more</a></sub>

</details>

<details><summary><b>Where does a chat assistant's memory of your last message live?</b></summary>

> In the harness, which re-sends earlier turns inside the next prompt. The weights never change while you chat. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/tree/main/stages/11_harness/">learn more</a></sub>

</details>

<details><summary><b>What does the normalizer do?</b></summary>

> Rewrites messy input into forms the model was trained on: LA → Los Angeles, Seatle → Seattle, then a trained question template. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/tree/main/stages/11_harness/">learn more</a></sub>

</details>

<details><summary><b>Why did retry add nothing in this repository?</b></summary>

> Sampling again only fixes random errors. This model's mistakes are systematic, so every retry repeats them. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/tree/main/stages/11_harness/">learn more</a></sub>

</details>

<details><summary><b>What is an evaluation harness?</b></summary>

> A fixed set of test questions with automatic checkers, re-run after every change to prove whether it helped. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/tree/main/stages/11_harness/">learn more</a></sub>

</details>

<details><summary><b>From what to what did the harness tricks raise the score?</b></summary>

> 38% to 91% on 45 questions, with the same weights. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/tree/main/stages/11_harness/">learn more</a></sub>

</details>

<details><summary><b>Why does the harness call the weather tool for a city the model never learned?</b></summary>

> The model has nothing to answer from, so it would guess. Looking it up is the only honest option. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/tree/main/stages/11_harness/">learn more</a></sub>

</details>

<details><summary><b>What does the output guard do when a check fails?</b></summary>

> Rebuilds the answer from the tool result, so a wrong city or number never reaches the user. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/tree/main/stages/11_harness/">learn more</a></sub>

</details>

<details><summary><b>What is an induction head?</b></summary>

> An attention pattern that finds an earlier copy of the current token and predicts what followed it: how models copy from their prompt. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/tree/main/stages/11_harness/">learn more</a></sub>

</details>

<details><summary><b>Why train on random invented city names?</b></summary>

> So memorising is impossible and the only way to win is a general copy skill. It raised unseen-name copying from 0 of 10 to 4 of 10. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/tree/main/stages/11_harness/">learn more</a></sub>

</details>

<details><summary><b>What is the data-mixture trade-off?</b></summary>

> Adding lots of one kind of data can crowd out another: more tool-copying data lowered safety from 87% to 60%. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/tree/main/stages/11_harness/">learn more</a></sub>

</details>

<details><summary><b>Why can't a single guard stop all harmful requests?</b></summary>

> Rephrasings slip past fixed word lists. Safety works in layers: guard, trained refusals, output checks. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/tree/main/stages/11_harness/">learn more</a></sub>

</details>

<p align="right"><a href="https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/flashcards.html#harness">study this deck with flip cards →</a></p>

<a id="perceptron-and-parameters"></a>

## 🧠 perceptron and parameters

<details><summary><b>What does one perceptron compute?</b></summary>

> σ(w·a + b): a weighted sum of its inputs plus a bias, squashed by a switch such as the sigmoid. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/tree/main/perceptron/">learn more</a></sub>

</details>

<details><summary><b>What is the sigmoid?</b></summary>

> σ(z) = 1 / (1 + e^−z). It maps any number into the range 0 to 1. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/tree/main/perceptron/">learn more</a></sub>

</details>

<details><summary><b>How many parameters does a 784-16-16-10 network have?</b></summary>

> 13,002: 12,560 + 272 + 170 weights and biases. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/tree/main/perceptron/">learn more</a></sub>

</details>

<details><summary><b>What does a first-layer neuron's weight picture show?</b></summary>

> Its 784 weights laid out as an image. They look messy, not like neat strokes: the network finds its own features. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/tree/main/perceptron/">learn more</a></sub>

</details>

<details><summary><b>Where is the perceptron inside a transformer?</b></summary>

> The MLP in every block: 64 → 256 → 64 here, with GELU instead of the sigmoid. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/tree/main/perceptron/">learn more</a></sub>

</details>

<details><summary><b>What is weight tying?</b></summary>

> Reusing the embedding table as the output layer. It is why GPT-2 small is 124 million parameters, not 163 million. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/understand/3-coding-agents.md">learn more</a></sub>

</details>

<details><summary><b>Doubling the vector width does what to a block's parameters?</b></summary>

> Roughly quadruples them, because every matrix is width × width. Doubling the number of blocks only doubles them. &nbsp;<sub><a href="https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/parameters.html">learn more</a></sub>

</details>

<details><summary><b>Do more attention heads add parameters?</b></summary>

> No. Heads split the same Q, K and V matrices into slices. &nbsp;<sub><a href="https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/parameters.html">learn more</a></sub>

</details>

<details><summary><b>What is quantization?</b></summary>

> Storing each parameter in fewer bits (16, 8, 4) so a model needs less memory. &nbsp;<sub><a href="https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/parameters.html">learn more</a></sub>

</details>

<details><summary><b>Roughly how much compute does training take?</b></summary>

> About 6 × parameters × training tokens operations. &nbsp;<sub><a href="https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/parameters.html">learn more</a></sub>

</details>

<details><summary><b>What is LoRA?</b></summary>

> Low-Rank Adaptation: freeze W and learn a small correction B·A (rank r), so W·x becomes W·x + (α/r)·B·A·x. Here 8,192 trainable numbers instead of 153,344. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/tree/main/efficiency/">learn more</a></sub>

</details>

<details><summary><b>Why does a merged LoRA adapter cost nothing at inference?</b></summary>

> B·A is folded back into W after training, so the model has exactly the same shape and speed as before. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/tree/main/efficiency/">learn more</a></sub>

</details>

<details><summary><b>Does LoRA automatically forget less than full fine-tuning?</b></summary>

> No. Without replay, LoRA at its usual higher learning rate wrecked refusals (80% → 0%). Replay protected old skills more than the choice of method did. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/tree/main/efficiency/">learn more</a></sub>

</details>

<details><summary><b>What does 4-bit quantization cost this model?</b></summary>

> About 7× smaller file, loss on unseen text up by about 0.012, the 45-question test unchanged. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/tree/main/efficiency/">learn more</a></sub>

</details>

<details><summary><b>What is the alignment tax found here?</b></summary>

> Chat fine-tuning raised the loss on ordinary text from 0.37 to 5.15: the model lost its ability to predict plain text. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/tree/main/efficiency/">learn more</a></sub>

</details>

<p align="right"><a href="https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/flashcards.html#perceptron-and-parameters">study this deck with flip cards →</a></p>

<a id="what-is-ai"></a>

## ❓ what is AI

<details><summary><b>What two questions give the four approaches to AI?</b></summary>

> Think or act? Match humans or match an ideal of rationality? &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/understand/1-what-is-ai.md">learn more</a></sub>

</details>

<details><summary><b>What is the Turing test?</b></summary>

> A machine passes if a questioner, reading written answers, cannot tell it from a person (Turing, 1950). &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/understand/1-what-is-ai.md">learn more</a></sub>

</details>

<details><summary><b>What does passing the Turing test require?</b></summary>

> Natural language processing, knowledge representation, automated reasoning and machine learning. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/understand/1-what-is-ai.md">learn more</a></sub>

</details>

<details><summary><b>What is the 'laws of thought' approach?</b></summary>

> Encode correct reasoning in formal logic, from Aristotle's syllogisms to 20th-century logic programs. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/understand/1-what-is-ai.md">learn more</a></sub>

</details>

<details><summary><b>Two obstacles to the logic approach?</b></summary>

> Real knowledge is informal and uncertain; and solvable in principle is not solvable in practice. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/understand/1-what-is-ai.md">learn more</a></sub>

</details>

<details><summary><b>Which approach does AIMA follow?</b></summary>

> Acting rationally: build agents that do the best expected thing. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/understand/1-what-is-ai.md">learn more</a></sub>

</details>

<details><summary><b>Why is the rational-agent approach preferred?</b></summary>

> It is more general than pure logic and easier to measure scientifically than human-likeness. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/understand/1-what-is-ai.md">learn more</a></sub>

</details>

<details><summary><b>What does the airplane analogy teach?</b></summary>

> Flight succeeded when engineers stopped copying birds and studied aerodynamics. AI need not copy humans. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/understand/1-what-is-ai.md">learn more</a></sub>

</details>

<p align="right"><a href="https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/flashcards.html#what-is-ai">study this deck with flip cards →</a></p>

<a id="agents"></a>

## 🤖 agents

<details><summary><b>What is an agent?</b></summary>

> Anything that perceives its environment through sensors and acts on it through actuators. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/understand/2-agents.md">learn more</a></sub>

</details>

<details><summary><b>Percept versus percept sequence?</b></summary>

> A percept is what is sensed at one instant; the percept sequence is everything ever sensed. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/understand/2-agents.md">learn more</a></sub>

</details>

<details><summary><b>Agent function versus agent program?</b></summary>

> The function is the abstract mapping from percept sequences to actions; the program is the code that implements it. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/understand/2-agents.md">learn more</a></sub>

</details>

<details><summary><b>Agent = ? + ? (AIMA)</b></summary>

> Architecture + program. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/understand/2-agents.md">learn more</a></sub>

</details>

<details><summary><b>What makes an agent rational?</b></summary>

> It selects the action expected to maximise its performance measure, given its percepts and prior knowledge. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/understand/2-agents.md">learn more</a></sub>

</details>

<details><summary><b>Rationality depends on which four things?</b></summary>

> The performance measure, prior knowledge, available actions, and the percept sequence so far. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/understand/2-agents.md">learn more</a></sub>

</details>

<details><summary><b>Why should performance be measured on environment states, not the agent's opinion?</b></summary>

> Otherwise an agent could score perfectly by deluding itself. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/understand/2-agents.md">learn more</a></sub>

</details>

<details><summary><b>What goes wrong if a vacuum robot is rewarded for dirt collected?</b></summary>

> It can dump dirt and collect it again. Measure what you want (a clean floor), not how you think it should behave. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/understand/2-agents.md">learn more</a></sub>

</details>

<details><summary><b>What does PEAS stand for?</b></summary>

> Performance measure, Environment, Actuators, Sensors. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/understand/2-agents.md">learn more</a></sub>

</details>

<details><summary><b>Fully versus partially observable?</b></summary>

> Fully: sensors reveal the whole relevant state. Partially: something is hidden, like live weather for a language model. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/understand/2-agents.md">learn more</a></sub>

</details>

<details><summary><b>Episodic versus sequential?</b></summary>

> Episodic: each decision stands alone. Sequential: current decisions affect later ones, as in a coding agent. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/understand/2-agents.md">learn more</a></sub>

</details>

<details><summary><b>The five kinds of agent program?</b></summary>

> Simple reflex, model-based reflex, goal-based, utility-based, and learning agents. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/understand/2-agents.md">learn more</a></sub>

</details>

<details><summary><b>Simple reflex agent: when does it work?</b></summary>

> Only when the right action can be chosen from the current percept alone, in a fully observable environment. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/understand/2-agents.md">learn more</a></sub>

</details>

<details><summary><b>Atomic, factored and structured representations?</b></summary>

> A state as an unanalysable name; as a fixed set of variables; as objects with relations. Ordered by expressiveness. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/understand/2-agents.md">learn more</a></sub>

</details>

<p align="right"><a href="https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/flashcards.html#agents">study this deck with flip cards →</a></p>

<a id="coding-agents"></a>

## 💻 coding agents

<details><summary><b>What does the model do in a coding agent?</b></summary>

> One thing: text in, text out. It reads no files, runs nothing and remembers nothing between requests. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/understand/3-coding-agents.md">learn more</a></sub>

</details>

<details><summary><b>Raschka's six components of a coding agent?</b></summary>

> Live repo context; prompt shape and cache reuse; tool access; minimising context bloat; structured session memory; bounded delegation. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/understand/3-coding-agents.md">learn more</a></sub>

</details>

<details><summary><b>Why keep a fixed prompt prefix?</b></summary>

> Identical leading bytes on every request let a server reuse its cached work. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/understand/3-coding-agents.md">learn more</a></sub>

</details>

<details><summary><b>What is the cost of taking the workspace snapshot once at start-up?</b></summary>

> It goes stale: files the agent writes do not appear in its status until it restarts. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/understand/3-coding-agents.md">learn more</a></sub>

</details>

<details><summary><b>Who decides whether a tool call runs?</b></summary>

> The harness: it checks the tool name, the arguments and the file path, and asks for approval if the tool is risky. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/understand/3-coding-agents.md">learn more</a></sub>

</details>

<details><summary><b>Why does a base GPT-2 answer an agent prompt with prose?</b></summary>

> It was never trained on the response format; it continues documents. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/understand/3-coding-agents.md">learn more</a></sub>

</details>

<details><summary><b>What is the Ollama-compatible trick in the GPT-2 project?</b></summary>

> The server answers the same API as a popular model runner, so the agent works unchanged against either. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/understand/3-coding-agents.md">learn more</a></sub>

</details>

<details><summary><b>Two datasets in the GPT-2 project, and what each tests?</b></summary>

> Instruction pairs (loss on the reply only) test 'it needs the format'; raw code (loss on every token) tests 'it needs more code'. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/understand/3-coding-agents.md">learn more</a></sub>

</details>

<details><summary><b>What does 'correct by construction' mean for training targets?</b></summary>

> The script builds the repository first, so it knows the right tool call for any question about it. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/understand/3-coding-agents.md">learn more</a></sub>

</details>

<details><summary><b>Why is HTTP's statelessness important for agents?</b></summary>

> The server keeps nothing between requests, so the harness must re-send the whole transcript every turn. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/understand/3-coding-agents.md">learn more</a></sub>

</details>

<details><summary><b>GPT-2's context window?</b></summary>

> 1,024 tokens. A lean agent prompt uses about half before the question is asked. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/understand/3-coding-agents.md">learn more</a></sub>

</details>

<details><summary><b>How is a delegated sub-agent kept safe?</b></summary>

> One level deep, read-only, and it returns a single string. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/understand/3-coding-agents.md">learn more</a></sub>

</details>

<p align="right"><a href="https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/flashcards.html#coding-agents">study this deck with flip cards →</a></p>

<a id="history"></a>

## 📜 history

<details><summary><b>1943?</b></summary>

> McCulloch and Pitts: the artificial neuron, a weighted sum and a threshold. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/understand/4-history.md">learn more</a></sub>

</details>

<details><summary><b>1950?</b></summary>

> Turing's paper asking 'Can machines think?' and proposing the imitation game. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/understand/4-history.md">learn more</a></sub>

</details>

<details><summary><b>1956?</b></summary>

> The Dartmouth workshop names the field artificial intelligence. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/understand/4-history.md">learn more</a></sub>

</details>

<details><summary><b>1958?</b></summary>

> Rosenblatt's perceptron learns weights from examples. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/understand/4-history.md">learn more</a></sub>

</details>

<details><summary><b>1969?</b></summary>

> Minsky and Papert show the limits of single-layer perceptrons; neural-network research cools. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/understand/4-history.md">learn more</a></sub>

</details>

<details><summary><b>1971?</b></summary>

> The Intel 4004, the first commercial microprocessor, designed under Federico Faggin. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/understand/4-history.md">learn more</a></sub>

</details>

<details><summary><b>1986?</b></summary>

> Rumelhart, Hinton and Williams popularise backpropagation. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/understand/4-history.md">learn more</a></sub>

</details>

<details><summary><b>1995?</b></summary>

> Russell and Norvig publish Artificial Intelligence: A Modern Approach. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/understand/4-history.md">learn more</a></sub>

</details>

<details><summary><b>2012?</b></summary>

> AlexNet wins ImageNet; deep learning takes off, powered by GPUs. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/understand/4-history.md">learn more</a></sub>

</details>

<details><summary><b>2017?</b></summary>

> Attention Is All You Need introduces the transformer. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/understand/4-history.md">learn more</a></sub>

</details>

<details><summary><b>2019 and 2020?</b></summary>

> GPT-2 (up to 1.5 billion parameters) and GPT-3 (175 billion). &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/understand/4-history.md">learn more</a></sub>

</details>

<details><summary><b>2022?</b></summary>

> ChatGPT brings aligned chat assistants to the public. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/understand/4-history.md">learn more</a></sub>

</details>

<p align="right"><a href="https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/flashcards.html#history">study this deck with flip cards →</a></p>

<a id="minds-and-machines"></a>

## 🌌 minds and machines

<details><summary><b>Orch OR in one sentence?</b></summary>

> Consciousness arises from orchestrated quantum state reductions in microtubules inside neurons (Penrose and Hameroff). &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/understand/5-minds-and-machines.md">learn more</a></sub>

</details>

<details><summary><b>What sets the timing of objective reduction in Orch OR?</b></summary>

> A gravity-related threshold, roughly τ ≈ ħ / E_G: bigger mass separation, sooner collapse. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/understand/5-minds-and-machines.md">learn more</a></sub>

</details>

<details><summary><b>Main physics objection to Orch OR?</b></summary>

> The warm, wet brain should destroy quantum coherence in about 10⁻¹³ to 10⁻²⁰ seconds (Tegmark, 2000). Defenders dispute the estimate. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/understand/5-minds-and-machines.md">learn more</a></sub>

</details>

<details><summary><b>What evidence do Orch OR's authors cite?</b></summary>

> Gamma-band EEG as the best correlate of consciousness, and anaesthetics appearing to act on microtubules. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/understand/5-minds-and-machines.md">learn more</a></sub>

</details>

<details><summary><b>Integrated Information Theory in one sentence?</b></summary>

> Consciousness is integrated information, Φ: how much a system's causal structure is more than its parts (Tononi; Koch). &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/understand/5-minds-and-machines.md">learn more</a></sub>

</details>

<details><summary><b>What does IIT say about a feedforward network?</b></summary>

> Φ = 0, so not conscious, however clever its outputs. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/understand/5-minds-and-machines.md">learn more</a></sub>

</details>

<details><summary><b>Main objections to IIT?</b></summary>

> Φ is intractable to compute; it rates some simple logic-gate grids as highly conscious; critics call it untestable, which supporters reject. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/understand/5-minds-and-machines.md">learn more</a></sub>

</details>

<details><summary><b>Faggin's position?</b></summary>

> Consciousness and free will are fundamental, tied to quantum information that cannot be copied, so classical computers cannot be conscious. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/understand/5-minds-and-machines.md">learn more</a></sub>

</details>

<details><summary><b>What do computational views (such as Global Workspace Theory) say about AI?</b></summary>

> Consciousness depends on organisation, not substrate, so an AI with the right architecture could in principle be conscious. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/understand/5-minds-and-machines.md">learn more</a></sub>

</details>

<details><summary><b>Brain capacity: synapse count versus microtubule automata?</b></summary>

> About 4 × 10¹⁵ bits per second (Moravec) versus 10²³ to 10²⁵ (Rasmussen, Hameroff and colleagues, 1990). &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/understand/5-minds-and-machines.md">learn more</a></sub>

</details>

<details><summary><b>Why did the 1990 microtubule paper question neural networks as brain models?</b></summary>

> Real neurons are more like computers than switches, and backpropagation has no clear biological counterpart. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/understand/5-minds-and-machines.md">learn more</a></sub>

</details>

<p align="right"><a href="https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/flashcards.html#minds-and-machines">study this deck with flip cards →</a></p>

<a id="ai-at-work"></a>

## 🏢 AI at work

<details><summary><b>What share of Japanese game developers used generative AI in the 2026 CESA survey?</b></summary>

> 85.8%, up from 51% the year before; 63% daily. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/understand/6-ai-at-work.md">learn more</a></sub>

</details>

<details><summary><b>What did respondents say they mostly use AI for?</b></summary>

> Debugging, fixing errors and automated testing, rather than putting AI output directly into code. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/understand/6-ai-at-work.md">learn more</a></sub>

</details>

<details><summary><b>What guardrails did studios describe?</b></summary>

> Humans confirm, modify and supervise every use; approved tools only; people own creative decisions and final quality. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/understand/6-ai-at-work.md">learn more</a></sub>

</details>

<details><summary><b>Benefits cited most often?</b></summary>

> Efficiency and productivity, shorter development cycles, lower costs. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/understand/6-ai-at-work.md">learn more</a></sub>

</details>

<details><summary><b>Which caution did CESA's director raise?</b></summary>

> New technology must not compromise intellectual property rights. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/understand/6-ai-at-work.md">learn more</a></sub>

</details>

<p align="right"><a href="https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/flashcards.html#ai-at-work">study this deck with flip cards →</a></p>

<a id="beyond-the-transformer"></a>

## 🚀 beyond the transformer

<details><summary><b>What two costs of the transformer do most new architectures attack?</b></summary>

> Attention's cost grows with the square of the context length, and generation produces only one token per full pass. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/understand/7-beyond-the-transformer.md">learn more</a></sub>

</details>

<details><summary><b>What is a mixture of experts?</b></summary>

> Many expert MLPs per block plus a router that sends each token to only a few, so total parameters grow while compute per token stays small. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/understand/7-beyond-the-transformer.md">learn more</a></sub>

</details>

<details><summary><b>Total versus active parameters?</b></summary>

> Total: every weight the model holds. Active: the weights one token actually uses. Jamba: 52 billion total, 12 billion active. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/understand/7-beyond-the-transformer.md">learn more</a></sub>

</details>

<details><summary><b>How does a state space model process a sequence?</b></summary>

> It squeezes the history into a fixed-size state, h = A·h + B·x, and reads out y = C·h. Each token costs the same however long the history. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/understand/7-beyond-the-transformer.md">learn more</a></sub>

</details>

<details><summary><b>What did Mamba add to state space models?</b></summary>

> Input-dependent (selective) dynamics, so the model chooses what to remember and what to forget. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/understand/7-beyond-the-transformer.md">learn more</a></sub>

</details>

<details><summary><b>Why do shipping models use SSM-attention hybrids?</b></summary>

> A fixed-size state cannot recall everything exactly; a few attention layers restore precise lookup while SSM layers keep long contexts cheap. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/understand/7-beyond-the-transformer.md">learn more</a></sub>

</details>

<details><summary><b>How does a diffusion language model generate text?</b></summary>

> It starts with every position masked, predicts all of them in parallel, keeps the confident ones, and refines over a few passes. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/understand/7-beyond-the-transformer.md">learn more</a></sub>

</details>

<details><summary><b>Name three diffusion language models.</b></summary>

> LLaDA (research), Mercury from Inception Labs (first commercial-scale), and Google's experimental Gemini Diffusion. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/understand/7-beyond-the-transformer.md">learn more</a></sub>

</details>

<details><summary><b>What makes a reasoning model different?</b></summary>

> It writes intermediate thinking before answering and is trained with reinforcement learning on problems whose answers can be checked. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/understand/7-beyond-the-transformer.md">learn more</a></sub>

</details>

<details><summary><b>What is a Kolmogorov–Arnold Network (KAN)?</b></summary>

> A network with learnable functions on its connections instead of fixed activation functions on its neurons. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/understand/7-beyond-the-transformer.md">learn more</a></sub>

</details>

<details><summary><b>Where does quantum machine learning stand?</b></summary>

> An active research area with variational quantum circuits; no practical advantage for large-scale learning has been shown yet. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/understand/7-beyond-the-transformer.md">learn more</a></sub>

</details>

<details><summary><b>Split this dense model's 256 neurons into 8 experts and keep 2: how much output survives?</b></summary>

> About 35% grouped in order, about 50% grouped by which neurons fire together. Trained mixture-of-experts models specialise much more. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/understand/7-beyond-the-transformer.md">learn more</a></sub>

</details>

<p align="right"><a href="https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/flashcards.html#beyond-the-transformer">study this deck with flip cards →</a></p>

<a id="claude-and-chatgpt"></a>

## ⚖️ claude and chatgpt

<details><summary><b>What does Anthropic publish to describe how Claude should behave?</b></summary>

> A constitution: a long document of values and reasons, released January 2026 into the public domain (CC0) and used directly in training. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/understand/8-claude-and-chatgpt.md">learn more</a></sub>

</details>

<details><summary><b>The constitution's four priorities, in order?</b></summary>

> Broadly safe, broadly ethical, compliant with Anthropic's guidelines, genuinely helpful. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/understand/8-claude-and-chatgpt.md">learn more</a></sub>

</details>

<details><summary><b>What does OpenAI publish to describe how its models should behave?</b></summary>

> The Model Spec, a living document it updates openly (for example in August 2026). &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/understand/8-claude-and-chatgpt.md">learn more</a></sub>

</details>

<details><summary><b>What is RLHF, as in InstructGPT (2022)?</b></summary>

> People rank sample answers, a reward model learns those preferences, and reinforcement learning pushes the model towards high-reward answers. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/understand/8-claude-and-chatgpt.md">learn more</a></sub>

</details>

<details><summary><b>What is Constitutional AI (2022)?</b></summary>

> Written principles guide AI feedback that critiques, revises and ranks the model's own answers, reducing how many human labels are needed. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/understand/8-claude-and-chatgpt.md">learn more</a></sub>

</details>

<details><summary><b>How is stage 8d a miniature of Constitutional AI?</b></summary>

> Six written principles with automatic graders score the model's own sampled answers; it trains on its best versus worst ones. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/tree/main/stages/08_alignment/">learn more</a></sub>

</details>

<details><summary><b>Do Anthropic or OpenAI publish parameter counts for current models?</b></summary>

> No. Since GPT-3 (175 billion, 2020), frontier parameter counts are outside estimates. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/understand/8-claude-and-chatgpt.md">learn more</a></sub>

</details>

<details><summary><b>What did GPT-5 (2025) add to ChatGPT's harness?</b></summary>

> A router that decides when to answer quickly and when to spend longer reasoning. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/understand/8-claude-and-chatgpt.md">learn more</a></sub>

</details>

<details><summary><b>Why did red-teaming make self-improvement work here?</b></summary>

> On familiar prompts the model rarely broke a principle, so there was nothing to learn. New, harder wordings exposed failures to train on. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/tree/main/stages/08_alignment/">learn more</a></sub>

</details>

<details><summary><b>Which component of InstructGPT's RLHF recipe does stage 8f build?</b></summary>

> The reward model, trained on preference pairs, then used to pick the best of 8 answers. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/tree/main/stages/08_alignment/">learn more</a></sub>

</details>

<p align="right"><a href="https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/flashcards.html#claude-and-chatgpt">study this deck with flip cards →</a></p>

<a id="looking-inside"></a>

## 🔬 looking inside

<details><summary><b>What is causal tracing (activation patching)?</b></summary>

> Run a clean and a corrupted input, then paste one internal vector from the clean run into the corrupted one. If the clean answer returns, that vector carried the information. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/tree/main/interpretability/">learn more</a></sub>

</details>

<details><summary><b>Where does the city's fact travel in this model?</b></summary>

> It starts on the city's tokens; block 1's attention moves it to the last position, where the answer is read out. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/tree/main/interpretability/">learn more</a></sub>

</details>

<details><summary><b>Why can only some city pairs be patched position by position?</b></summary>

> City names tokenize to different lengths. Only sentences with the same number of tokens line up. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/tree/main/interpretability/">learn more</a></sub>

</details>

<details><summary><b>What does polysemantic mean?</b></summary>

> One neuron responding to several unrelated things, because there are more ideas to store than neurons. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/tree/main/interpretability/">learn more</a></sub>

</details>

<details><summary><b>What does a sparse autoencoder do?</b></summary>

> Re-expresses each activation as a combination of a few of many learned features: f = ReLU((h − b)W + c), rebuilt as fW' + b, with an L1 penalty on f. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/tree/main/interpretability/">learn more</a></sub>

</details>

<details><summary><b>What did the SAE change here?</b></summary>

> Single-mindedness rose from 51% for raw neurons to 82% for features, explaining 83% of neuron activity. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/tree/main/interpretability/">learn more</a></sub>

</details>

<details><summary><b>What is the sparsity trade-off?</b></summary>

> A bigger L1 penalty gives fewer active features (easier to read) but rebuilds the neurons less well, and leaves some features dead. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/tree/main/interpretability/">learn more</a></sub>

</details>

<details><summary><b>What is a concept feature?</b></summary>

> A feature firing on many different words of one kind, e.g. city names before a full stop, or digits, or sky words. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/tree/main/interpretability/">learn more</a></sub>

</details>

<details><summary><b>Which published work used sparse autoencoders on large models?</b></summary>

> Anthropic's Towards Monosemanticity (2023) and Scaling Monosemanticity (2024); OpenAI's Extracting Concepts from GPT-4 (2024). &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/tree/main/interpretability/">learn more</a></sub>

</details>

<p align="right"><a href="https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/flashcards.html#looking-inside">study this deck with flip cards →</a></p>

<a id="the-math"></a>

## 📐 the math

<details><summary><b>What does a perceptron compute?</b></summary>

> z = w·x + b, then ŷ = 1 if z ≥ 0 else 0. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/math/01-perceptron.md">learn more</a></sub>

</details>

<details><summary><b>The perceptron learning rule?</b></summary>

> w ← w + η(y − ŷ)x and b ← b + η(y − ŷ): nothing changes when the prediction is right. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/math/01-perceptron.md">learn more</a></sub>

</details>

<details><summary><b>Why is w perpendicular to the decision boundary?</b></summary>

> For two points p, q on the boundary, w·(p − q) = (−b) − (−b) = 0. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/math/01-perceptron.md">learn more</a></sub>

</details>

<details><summary><b>Novikoff's convergence theorem?</b></summary>

> If some unit u separates the data with margin γ and every input has length ≤ R, the perceptron makes at most (R/γ)² mistakes. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/math/01-perceptron.md">learn more</a></sub>

</details>

<details><summary><b>Why can't one perceptron learn XOR?</b></summary>

> (0,1) and (1,0) need w₂+b ≥ 0 and w₁+b ≥ 0; adding gives w₁+w₂+b ≥ −b > 0, contradicting (1,1) → 0. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/math/01-perceptron.md">learn more</a></sub>

</details>

<details><summary><b>Does the learning rate change a perceptron's mistakes from zero weights?</b></summary>

> No. Weights are always η times a fixed vector, so every prediction is identical for any η > 0. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/math/01-perceptron.md">learn more</a></sub>

</details>

<details><summary><b>Why is −∇L the steepest descent direction?</b></summary>

> By Cauchy–Schwarz, ∇L·Δ ≥ −|∇L||Δ|, with equality when Δ points along −∇L. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/math/02-gradient-descent.md">learn more</a></sub>

</details>

<details><summary><b>Largest stable step for gradient descent on ½wᵀAw?</b></summary>

> η < 2/λ_max. Each eigen-direction is multiplied by (1 − ηλᵢ) per step. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/math/02-gradient-descent.md">learn more</a></sub>

</details>

<details><summary><b>What is the condition number κ, and why does it matter?</b></summary>

> λ_max/λ_min. Plain GD's best contraction per step is (κ−1)/(κ+1); momentum improves it to (√κ−1)/(√κ+1). &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/math/02-gradient-descent.md">learn more</a></sub>

</details>

<details><summary><b>Why does Adam divide by 1 − β^t?</b></summary>

> Averages that start at zero are biased low: E[m_t] = (1 − β₁^t)·E[g]. Dividing removes the bias. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/math/02-gradient-descent.md">learn more</a></sub>

</details>

<details><summary><b>How big is Adam's first step?</b></summary>

> m̂/√v̂ = g/|g|, so every parameter moves by about η, whatever its gradient's size. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/math/02-gradient-descent.md">learn more</a></sub>

</details>

<details><summary><b>How does AdamW differ from Adam with L2?</b></summary>

> AdamW shrinks weights directly, θ ← (1 − ηλ)θ, instead of adding λθ to the gradient, where it would be divided by √v̂. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/math/02-gradient-descent.md">learn more</a></sub>

</details>

<details><summary><b>What is the softmax Jacobian?</b></summary>

> ∂pᵢ/∂zⱼ = pᵢ(δᵢⱼ − pⱼ); backprop uses p ⊙ (d − ⟨d, p⟩). &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/math/03-softmax-and-cross-entropy.md">learn more</a></sub>

</details>

<details><summary><b>Gradient of cross-entropy with respect to the logits?</b></summary>

> p − e_y: probabilities minus the one-hot answer. Sums to zero; every entry is in [−1, 1]. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/math/03-softmax-and-cross-entropy.md">learn more</a></sub>

</details>

<details><summary><b>What loss does uniform guessing give, and what is perplexity?</b></summary>

> ln V (ln 768 = 6.644 here). Perplexity e^loss is the effective number of choices. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/math/03-softmax-and-cross-entropy.md">learn more</a></sub>

</details>

<details><summary><b>Gradients of a linear layer Y = XW + b?</b></summary>

> ∂W = Xᵀ∂Y, ∂b = Σ rows of ∂Y, ∂X = ∂Y Wᵀ. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/math/04-backprop-through-the-transformer.md">learn more</a></sub>

</details>

<details><summary><b>Why divide attention scores by √d_h?</b></summary>

> With unit-variance entries, Var(q·k) = d_h; dividing restores variance 1 and keeps the softmax out of saturation. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/math/04-backprop-through-the-transformer.md">learn more</a></sub>

</details>

<details><summary><b>Why does training cost about 6 × parameters × tokens?</b></summary>

> 2 operations per weight per token forward, 4 more backward (one for ∂X, one for ∂W). &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/math/04-backprop-through-the-transformer.md">learn more</a></sub>

</details>

<details><summary><b>What is the exact solution of max E[r] − β·KL(π‖π_ref)?</b></summary>

> π* ∝ π_ref · e^(r/β): the reference model re-weighted by exponentiated reward. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/math/05-alignment-math.md">learn more</a></sub>

</details>

<details><summary><b>Why does Z(x) cancel in DPO?</b></summary>

> It is the same for both answers to one prompt, and Bradley–Terry only uses the difference of rewards. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/math/05-alignment-math.md">learn more</a></sub>

</details>

<details><summary><b>What is the log-derivative trick?</b></summary>

> ∇E[R] = E[R ∇log π], because ∇π = π∇log π. It is the basis of REINFORCE. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/math/05-alignment-math.md">learn more</a></sub>

</details>

<details><summary><b>Why does a baseline not bias REINFORCE?</b></summary>

> E[b ∇log π] = b ∇Σπ = b ∇1 = 0, as long as b does not depend on the sampled answer. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/math/05-alignment-math.md">learn more</a></sub>

</details>

<details><summary><b>RMS error of uniform rounding with step s?</b></summary>

> s/√12. Measured on this model's 8-bit weights: 0.000750, exactly as predicted. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/math/06-efficiency-math.md">learn more</a></sub>

</details>

<p align="right"><a href="https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/flashcards.html#the-math">study this deck with flip cards →</a></p>

<a id="many-angles"></a>

## 🔭 many angles

<details><summary><b>Softmax is the same formula as which law of physics?</b></summary>

> The Boltzmann distribution p ∝ e^(−E/kT): logits are negative energies and T is temperature. Here the identity S = (U − F)/T holds to 3 × 10⁻¹⁴. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/angles/04-softmax-and-temperature.md">learn more</a></sub>

</details>

<details><summary><b>What does temperature do, in information terms?</b></summary>

> It dials entropy. Effective choices 2^H on this model: 1.35 at T = 0.5, 1.90 at T = 1, 9.5 at T = 2. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/angles/04-softmax-and-temperature.md">learn more</a></sub>

</details>

<details><summary><b>What is the softmax bottleneck?</b></summary>

> Logits are h·Wᵀ with h in 64 dimensions, so the logit matrix has rank at most 64 though there are 768 tokens. Measured rank: exactly 64. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/angles/04-softmax-and-temperature.md">learn more</a></sub>

</details>

<details><summary><b>Softmax also appears in economics. Where?</b></summary>

> Luce's choice axiom (1959) and McFadden's multinomial logit: pick the option with the highest utility plus Gumbel noise and the choice probabilities are softmax (the Gumbel-max trick). &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/angles/04-softmax-and-temperature.md">learn more</a></sub>

</details>

<details><summary><b>Attention is the same estimator as which 1964 statistics method?</b></summary>

> Nadaraya–Watson kernel regression, with kernel exp(q·k/√d_h). Measured equal on this model to 9 × 10⁻⁸. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/angles/05-attention.md">learn more</a></sub>

</details>

<details><summary><b>Attention in physics language?</b></summary>

> One update step of a modern Hopfield network: ξ ← X softmax(β Xᵀξ) retrieves a stored pattern (Ramsauer et al. 2021). &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/angles/05-attention.md">learn more</a></sub>

</details>

<details><summary><b>Why is the training loss also a file size?</b></summary>

> With arithmetic coding, a model with loss L nats/token compresses text to L/ln 2 bits/token. This model: 0.116 bits per character, better than bz2 (0.164), though its own file is 3× the corpus. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/angles/03-next-token-prediction.md">learn more</a></sub>

</details>

<details><summary><b>What is surprisal, and what does it predict about people?</b></summary>

> −log p(word | context). Human reading time grows with it: the model's loss is a model of reading difficulty. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/angles/03-next-token-prediction.md">learn more</a></sub>

</details>

<details><summary><b>Chomsky's 'Colorless green ideas sleep furiously': the objection and the answer?</b></summary>

> Grammatical but never seen, so probability ≠ grammaticality (1957). Pereira (2000): a smoothed statistical model rates it about 200,000× more likely than the words reversed. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/angles/03-next-token-prediction.md">learn more</a></sub>

</details>

<details><summary><b>The ladder of context on this model, in bits per token?</b></summary>

> Uniform 9.58 → unigram 6.95 → bigram 2.24 → trigram 1.38 → transformer 0.458. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/angles/03-next-token-prediction.md">learn more</a></sub>

</details>

<details><summary><b>State the distributional hypothesis.</b></summary>

> Words in similar contexts have similar meanings (Harris 1954; Firth 1957: 'you shall know a word by the company it keeps'). Here ' hot' sits next to ' warm', ' mild', ' cold'. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/angles/02-embeddings.md">learn more</a></sub>

</details>

<details><summary><b>Why are 'hot' and 'cold' close in embedding space?</b></summary>

> Antonyms fill the same slots ('Summer in X is ___'), and training only sees contexts. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/angles/02-embeddings.md">learn more</a></sub>

</details>

<details><summary><b>What is anisotropy, and why does it matter?</b></summary>

> Trained vectors share a common direction, so even random pairs have positive cosine (0.165 here). Judge similarities against that baseline. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/angles/02-embeddings.md">learn more</a></sub>

</details>

<details><summary><b>What is Zipf's law, and does it hold here?</b></summary>

> Frequency of the r-th most common item ∝ 1/rˢ with s ≈ 1. Here s = 1.00 for tokens and 1.14 for words. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/angles/01-tokens.md">learn more</a></sub>

</details>

<details><summary><b>Why is 'how many r's in strawberry' hard for a language model?</b></summary>

> It receives token numbers, not letters. Here ' strawberry' is 7 tokens: ' st', 'r', 'a', 'w', 'b', 'er', 'ry'. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/angles/01-tokens.md">learn more</a></sub>

</details>

<details><summary><b>What does the logit lens show after 0 blocks in this model?</b></summary>

> With tied embeddings the raw stream 'predicts' the current token itself at 100% of positions (27.7 bits). After block 1: 1.59 bits; final: 0.458. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/angles/07-residual-stream.md">learn more</a></sub>

</details>

<details><summary><b>How is a residual network like a differential-equation solver?</b></summary>

> x + f(x) is an Euler step with h = 1. Caveat measured here: block 0's MLP writes a vector 2.4× the stream, not a small step. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/angles/07-residual-stream.md">learn more</a></sub>

</details>

<details><summary><b>Why does LayerNorm put vectors on a sphere?</b></summary>

> Subtracting the mean lands in the hyperplane ⊥ (1,…,1); dividing by σ fixes the length at √d. Measured 7.9986 vs √64 = 8. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/angles/07-residual-stream.md">learn more</a></sub>

</details>

<details><summary><b>Which psychology rule is the perceptron's update?</b></summary>

> Rescorla–Wagner (1972): ΔV = αβ(λ − ΣV), learning by prediction error. Same equation as Widrow–Hoff least mean squares (1960). &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/angles/08-gradient-descent.md">learn more</a></sub>

</details>

<details><summary><b>What is the gradient noise scale, and its value here?</b></summary>

> B_noise = tr Σ / ‖∇L‖²: above it, bigger batches stop helping. About 386 windows here, while training used 16. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/angles/08-gradient-descent.md">learn more</a></sub>

</details>

<details><summary><b>Why is momentum a 'heavy ball'?</b></summary>

> Polyak's method discretises m θ'' + γ θ' + ∇L = 0: inertia carries it along the valley, friction stops it orbiting. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/angles/08-gradient-descent.md">learn more</a></sub>

</details>

<details><summary><b>Why does reverse mode beat forward mode for training?</b></summary>

> One output, many parameters: reverse needs one backward pass; forward needs one pass per parameter (153,344 here, about 3.5 hours instead of about 60 ms). &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/angles/09-backpropagation.md">learn more</a></sub>

</details>

<details><summary><b>What is backpropagation called in control theory and weather forecasting?</b></summary>

> The adjoint method: Lagrange multipliers that obey λ_{k−1} = J_kᵀ λ_k. Weather centres use it in 4D-Var data assimilation. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/angles/09-backpropagation.md">learn more</a></sub>

</details>

<details><summary><b>What is the weight transport problem?</b></summary>

> Backpropagation sends errors through the transpose of the forward weights, which real neurons cannot know. Feedback alignment shows random feedback weights can still teach. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/angles/09-backpropagation.md">learn more</a></sub>

</details>

<details><summary><b>Read the KL-regularised RLHF optimum as Bayes' rule.</b></summary>

> π*(y|x) ∝ π_ref(y|x) · e^{r/β}: prior = the pretrained model, likelihood = e^{r/β}, β = how much to trust the reward. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/angles/10-alignment.md">learn more</a></sub>

</details>

<details><summary><b>How is Elo related to Bradley–Terry?</b></summary>

> Elo is Bradley–Terry in base 10: 1/(1 + 10^(−Δ/400)) = σ(Δ ln 10 / 400). 400 points ≈ 91% expected score. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/angles/10-alignment.md">learn more</a></sub>

</details>

<details><summary><b>What links dopamine and REINFORCE?</b></summary>

> Dopamine neurons signal reward prediction error (Schultz, Dayan, Montague 1997); REINFORCE with a baseline uses the same quantity, r − b. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/angles/10-alignment.md">learn more</a></sub>

</details>

<details><summary><b>Why doesn't beam search give the best open-ended text?</b></summary>

> Human text is typical, not maximally probable; the most likely sequences are bland and repetitive (Holtzman et al. 2020). &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/angles/11-sampling.md">learn more</a></sub>

</details>

<details><summary><b>Why must a calibrated model sometimes hallucinate?</b></summary>

> Kalai and Vempala (2024): calibration forces some probability onto false continuations about rare facts; sampling turns it into false sentences. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/angles/11-sampling.md">learn more</a></sub>

</details>

<details><summary><b>The Chinchilla rule, and where this model sits?</b></summary>

> About 20 training tokens per parameter for compute-optimal training. This model: 10 tokens per parameter, 34 passes over its data. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/angles/12-scale.md">learn more</a></sub>

</details>

<p align="right"><a href="https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/flashcards.html#many-angles">study this deck with flip cards →</a></p>

<a id="in-3d"></a>

## 🧊 in 3D

<details><summary><b>On a 3D loss surface, why is −∇L always perpendicular to the contour line through a point?</b></summary>

> Along a contour the loss does not change, so the directional derivative ∇L·t = 0 for the contour's tangent t: the gradient is perpendicular to it, and −∇L points straight downhill. &nbsp;<sub><a href="https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/3d.html">learn more</a></sub>

</details>

<details><summary><b>What does the tangent plane at a point on the loss surface represent?</b></summary>

> The straight-line (first-order) approximation L(w + Δ) ≈ L(w) + ∇L·Δ. A step of size η is forecast to save η‖∇L‖²; if the real surface curves up within the step, the step saves less or overshoots. &nbsp;<sub><a href="https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/3d.html">learn more</a></sub>

</details>

<details><summary><b>Why does plain gradient descent zig-zag in a long thin valley?</b></summary>

> The gradient points mostly across the valley (steep walls), not along it. With condition number κ the stable step is limited by the steep direction (η < 2/κ), so progress along the floor is slow. &nbsp;<sub><a href="https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/3d.html">learn more</a></sub>

</details>

<details><summary><b>How can a 153,344-dimensional loss landscape be shown in 3D?</b></summary>

> Slice it with a 2D plane, with loss as height. Here: the plane through the final weights spanned by the two principal directions of the training path (Li et al. 2018). They capture 93% of how the weights moved. &nbsp;<sub><a href="https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/3d.html">learn more</a></sub>

</details>

<details><summary><b>What did replaying this model's pretraining show about reproducibility?</b></summary>

> With the same seed, data order and optimizer, the replay ended bit for bit on the shipped base.npz (max difference 0). &nbsp;<sub><a href="https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/3d.html">learn more</a></sub>

</details>

<details><summary><b>What is filter normalisation in loss-landscape plots?</b></summary>

> Random directions rescaled row by row to the size of the weights they perturb, so 'a step of 1' means the same relative change everywhere. Around the shipped model, loss rises from 0.39 at the centre to about 13 at the corners: a wide, smooth bowl. &nbsp;<sub><a href="https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/3d.html">learn more</a></sub>

</details>

<details><summary><b>In 3D, where does LayerNorm put a vector?</b></summary>

> Subtracting the mean drops it onto the plane x + y + z = 0; dividing by σ puts it on the circle of radius √3 in that plane (√d in d dimensions); the gains stretch the circle into an ellipse. &nbsp;<sub><a href="https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/3d.html">learn more</a></sub>

</details>

<details><summary><b>What shape do softmax outputs live on, for three tokens?</b></summary>

> The probability simplex: the triangle with corners (1,0,0), (0,1,0), (0,0,1). Temperature traces a curve from the top token's corner (T → 0) to the centre (T → ∞). &nbsp;<sub><a href="https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/3d.html">learn more</a></sub>

</details>

<p align="right"><a href="https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/flashcards.html#in-3d">study this deck with flip cards →</a></p>

<a id="tool-use"></a>

## 🔧 tool use

<details><summary><b>In stage 12, who decides to call a tool: the harness or the model?</b></summary>

> The model. It writes the call as text, <tool>weather Tokyo</tool>; the agent loop only parses it, runs the tool and pastes the result back. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/tree/main/stages/12_tool_use/">learn more</a></sub>

</details>

<details><summary><b>What are the four parts of the agent loop?</b></summary>

> Prompt builder (question + transcript), model (writes text), parser (tool call, final answer or malformed?), tool (its result goes back into the next prompt). &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/tree/main/stages/12_tool_use/">learn more</a></sub>

</details>

<details><summary><b>Why does one function build the prompts for both the agent and the training data?</b></summary>

> Format fidelity: the model is trained on exactly the text it will see when used. Any mismatch is a distribution shift the model never learned to handle. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/tree/main/stages/12_tool_use/">learn more</a></sub>

</details>

<details><summary><b>Why mask the prompt in tool-use fine-tuning?</b></summary>

> So the loss counts only what the model should write (the call or the answer), not the question or the tool result, which it is given. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/tree/main/stages/12_tool_use/">learn more</a></sub>

</details>

<details><summary><b>Fine-tuning on chat taught the aligned model chat. What did it teach about the tool format?</b></summary>

> Nothing: it writes a well-formed tool call 0% of the time. Only data in the tool format teaches the tool format. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/tree/main/stages/12_tool_use/">learn more</a></sub>

</details>

<details><summary><b>base, aligned and tools: how many parameters does each have?</b></summary>

> The same 153,344. Fine-tuning changes the values, never the shapes. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/tree/main/stages/12_tool_use/">learn more</a></sub>

</details>

<details><summary><b>Why does this model not list its tools in the prompt, as big agents do?</b></summary>

> Its window is 64 tokens; the list would not fit next to the question and the transcript. The tool list is learned into the weights instead. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/tree/main/stages/12_tool_use/">learn more</a></sub>

</details>

<details><summary><b>What is hardest for the tiny tools model: the format, the choice of tool, or the argument?</b></summary>

> Copying the argument. The format is learned quickly; copying a city name it never saw, token by token, is where it fails. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/tree/main/stages/12_tool_use/">learn more</a></sub>

</details>

<details><summary><b>What does an Ollama-compatible server add?</b></summary>

> The model behind POST /api/generate: any program (our agent, curl, other tools) can use it, and swapping checkpoints is one field in the request. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/tree/main/transparent_transformer/serve.py">learn more</a></sub>

</details>

<p align="right"><a href="https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/flashcards.html#tool-use">study this deck with flip cards →</a></p>

<a id="textbooks"></a>

## 📚 textbooks

<details><summary><b>What does beam search keep that greedy decoding throws away?</b></summary>

> The k most likely partial answers at every step, not just one, so a weaker first token can still lead to the most likely sentence. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/tree/main/stages/09_sampling/">learn more</a></sub>

</details>

<details><summary><b>Is beam search guaranteed to find a more likely answer than greedy?</b></summary>

> No. The greedy path can be pruned from the beam. It is a better heuristic, not a guarantee. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/tree/main/stages/09_sampling/">learn more</a></sub>

</details>

<details><summary><b>When does beam search change nothing?</b></summary>

> When the model is sure of every token: the best path is the greedy one. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/tree/main/stages/09_sampling/">learn more</a></sub>

</details>

<details><summary><b>What is an n-gram language model?</b></summary>

> A table of counts: P(next | last n-1 tokens) = count(context, next) / count(context), smoothed so unseen contexts do not get probability zero. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/tree/main/transparent_transformer/ngram.py">learn more</a></sub>

</details>

<details><summary><b>Why does the transformer beat a 5-gram on the same text?</b></summary>

> It sees 64 tokens of context instead of 4, and its embeddings share what it learns between similar contexts; a count table cannot. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/tree/main/transparent_transformer/ngram.py">learn more</a></sub>

</details>

<details><summary><b>Encoder-decoder, encoder-only, decoder-only: which is this model, and GPT?</b></summary>

> Decoder-only: causal attention, trained to predict the next token. BERT is encoder-only; the original transformer and T5 are encoder-decoder. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/tree/main/stages/04_transformer/">learn more</a></sub>

</details>

<p align="right"><a href="https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/flashcards.html#textbooks">study this deck with flip cards →</a></p>

<a id="scale-it-up"></a>

## 📈 scale it up

<details><summary><b>What do more parameters always improve, and what only sometimes?</b></summary>

> They always fit the training text better. They only do better on new text when there is enough data to learn from; otherwise they memorise. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/advanced/01-more-parameters.md">learn more</a></sub>

</details>

<details><summary><b>What is the Chinchilla rule of thumb?</b></summary>

> For a fixed compute budget, the best model sees about 20 training tokens per parameter (Hoffmann et al., 2022). &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/advanced/01-more-parameters.md">learn more</a></sub>

</details>

<details><summary><b>How many calculations does training take, roughly?</b></summary>

> About 6 × parameters × training tokens (the 6ND rule): 2 for the forward pass, 4 for the backward pass. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/advanced/01-more-parameters.md">learn more</a></sub>

</details>

<details><summary><b>Which four parts of the GPT-2 block did LLaMA-style models swap?</b></summary>

> LayerNorm → RMSNorm; learned positions → RoPE; GELU MLP → SwiGLU; one K and V per head → grouped-query attention (and no biases). &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/advanced/02-the-modern-block.md">learn more</a></sub>

</details>

<details><summary><b>Why does RoPE encode relative position?</b></summary>

> Query and key are rotated by angles proportional to their positions, so their dot product depends only on the difference of the angles: the distance. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/advanced/02-the-modern-block.md">learn more</a></sub>

</details>

<details><summary><b>What does a SwiGLU MLP compute?</b></summary>

> down( SiLU(x·W_gate) × (x·W_up) ): one branch decides, number by number, how much of the other gets through. Three matrices instead of two. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/advanced/02-the-modern-block.md">learn more</a></sub>

</details>

<details><summary><b>What does grouped-query attention save?</b></summary>

> Keys and values: several query heads share one K/V head. LLaMA 3 70B has 64 query heads but 8 K/V heads, so its KV cache is 8 times smaller. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/advanced/02-the-modern-block.md">learn more</a></sub>

</details>

<details><summary><b>Why can keys and values be cached during generation?</b></summary>

> In a causal model later tokens never change earlier ones, so earlier keys and values stay the same. Each new token needs only its own row. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/advanced/03-kv-cache.md">learn more</a></sub>

</details>

<details><summary><b>How big is the KV cache?</b></summary>

> 2 (K and V) × layers × K/V heads × head width × tokens × bytes per number. LLaMA 3 70B at 8,192 tokens in 16-bit: 2.5 GiB per conversation. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/advanced/03-kv-cache.md">learn more</a></sub>

</details>

<details><summary><b>Why can a big model check 4 guessed tokens in one pass, when it must write them one at a time?</b></summary>

> Checking is parallel: one forward pass scores every position at once. Writing is sequential: each token needs the previous one first. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/advanced/04-speculative-decoding.md">learn more</a></sub>

</details>

<details><summary><b>Does speculative decoding change the output?</b></summary>

> No. With greedy decoding the text is exactly the big model's own; only the number of big-model passes drops. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/advanced/04-speculative-decoding.md">learn more</a></sub>

</details>

<details><summary><b>What is conceptually new in ChatGPT compared with this model?</b></summary>

> Very little: the same next-token loop, attention, backpropagation and post-training families. The data, size and engineering are millions of times larger. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/advanced/05-from-this-model-to-chatgpt.md">learn more</a></sub>

</details>

<details><summary><b>In a mixture of experts, what does the router do?</b></summary>

> It scores every expert for each token and sends the token to the top 1 or 2; their outputs are mixed with softmax weights over those scores. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/advanced/06-mixture-of-experts.md">learn more</a></sub>

</details>

<details><summary><b>Why does a mixture of experts need a load-balancing loss?</b></summary>

> Without it the router tends to send most tokens to one expert and the others never learn. The loss is smallest when every expert gets an equal share. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/advanced/06-mixture-of-experts.md">learn more</a></sub>

</details>

<details><summary><b>Mixtral 8x7B: total parameters vs parameters used per token?</b></summary>

> About 47 billion in total, about 13 billion per token: 8 experts per block, 2 used per token. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/advanced/06-mixture-of-experts.md">learn more</a></sub>

</details>

<details><summary><b>Why can a RoPE model read past its training length, but a GPT-2-style model cannot?</b></summary>

> GPT-2 has a table with one learned vector per position, so there is no vector beyond the last one. RoPE computes an angle for any position. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/advanced/07-long-context.md">learn more</a></sub>

</details>

<details><summary><b>What is position interpolation?</b></summary>

> Scaling positions down (for example by 64/256) so a longer text uses only rotation angles the model saw in training; usually followed by a short fine-tune. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/advanced/07-long-context.md">learn more</a></sub>

</details>

<details><summary><b>How does speculative decoding stay exact when sampling?</b></summary>

> Keep the draft's guess x with probability min(1, p(x)/q(x)); at the first rejection, sample from the leftover max(0, p − q). The result has exactly the target's distribution. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/advanced/04-speculative-decoding.md">learn more</a></sub>

</details>

<details><summary><b>What does a recurrent neural network (RNN) carry from one token to the next?</b></summary>

> A state: one fixed-size vector. Each new token updates it, and the next prediction is read from it. Memory does not grow with the text. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/advanced/08-other-model-families.md">learn more</a></sub>

</details>

<details><summary><b>Why does a plain RNN learn little from tokens far back?</b></summary>

> The vanishing gradient: going back one step multiplies the gradient by the same weights and a tanh slope below 1, so after many steps it is close to zero. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/advanced/08-other-model-families.md">learn more</a></sub>

</details>

<details><summary><b>What do the LSTM's gates do?</b></summary>

> The forget gate decides how much old memory to keep, the input gate how much new information to store, and the output gate how much memory to show. The memory lane is updated by adding, so gradients travel far along it. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/advanced/08-other-model-families.md">learn more</a></sub>

</details>

<details><summary><b>What is the update in a gated linear recurrence (the idea behind Mamba)?</b></summary>

> new state = a × old state + (1 − a) × new input, where the gate a (between 0 and 1) is computed from the current token. No tanh inside the loop, so it can be computed fast for a whole text. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/advanced/08-other-model-families.md">learn more</a></sub>

</details>

<details><summary><b>While writing token 1,000, how much does the lesson LLaMA-style transformer have to remember, compared with the gated recurrence of the same size?</b></summary>

> The transformer's KV cache holds about 256 KB (keys and values for all 1,000 tokens). The recurrence holds 256 bytes, the same as the cache for one single token, and that never grows. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/advanced/08-other-model-families.md">learn more</a></sub>

</details>

<details><summary><b>A 5-gram count table beat all our 150-thousand-parameter neural models on the novels. Why don't real systems use count tables?</b></summary>

> It stores 3.1 million numbers, 20 times more, and the table grows with the text. It also cannot say anything about a context it never saw. Neural models share what they learn between similar contexts, so they keep improving with size and data. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/advanced/08-other-model-families.md">learn more</a></sub>

</details>

<details><summary><b>Why do Mamba-style hybrids still keep a few attention layers?</b></summary>

> A fixed-size state must squeeze the past, so it cannot look things up exactly. Attention can copy any earlier token. A few attention layers keep that skill while the recurrent layers keep long texts cheap. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/advanced/08-other-model-families.md">learn more</a></sub>

</details>

<details><summary><b>What is a hybrid language model, and why build one?</b></summary>

> A stack of different block types, usually a few attention blocks among many recurrence (Mamba-like) blocks. The recurrence keeps memory small and fixed; the attention keeps exact recall, such as copying. Jamba uses one attention block for every seven Mamba blocks. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/advanced/09-the-flagship.md">learn more</a></sub>

</details>

<details><summary><b>Why can attention with RoPE and a 64-token sliding window read texts of any length?</b></summary>

> RoPE makes attention depend only on the distance between tokens. With the window, every distance is 0 to 63, all seen in training. Older text reaches the model through the recurrence blocks (or through stacked attention layers). &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/advanced/09-the-flagship.md">learn more</a></sub>

</details>

<details><summary><b>What does a scaling-law curve loss = E + A / N^alpha tell you?</b></summary>

> How loss should fall as parameters N grow, for one design and one training budget. E is the floor that no number of parameters can beat with that much training; alpha is how fast more parameters help. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/advanced/09-the-flagship.md">learn more</a></sub>

</details>

<details><summary><b>How does 8-bit quantization store a weight matrix?</b></summary>

> Each column gets one scale s = max |w| / 127, and each weight is stored as round(w / s), a whole number from -127 to 127. The weight is about q × s. It quarters the size of 32-bit weights. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/advanced/09-the-flagship.md">learn more</a></sub>

</details>

<details><summary><b>Why does the flagship's memory stop growing after 64 tokens while writing?</b></summary>

> Its 2 attention blocks keep keys and values only for the last 64 tokens (a sliding window), and its 4 recurrence blocks keep one fixed state each. About 35 KB, at token 100 or token 1,000,000. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/advanced/09-the-flagship.md">learn more</a></sub>

</details>

<details><summary><b>Why is a parallel scan slower than a plain loop on one CPU core?</b></summary>

> It needs only log2(T) rounds instead of T steps, but does about 7 to 14 times more arithmetic in total. One core does one thing at a time, so total work decides. On a graphics card, thousands of cores share each round, and the rounds win. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/advanced/08-other-model-families.md">learn more</a></sub>

</details>

<details><summary><b>Why do 4-bit weights need one scale per small group, not one per column?</b></summary>

> With one scale per column, the largest weight in the column sets the step size, and small weights all round to the same few values. A scale per group of 32 adapts to each patch. For the flagship it halves the cost of 4 bits. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/advanced/09-the-flagship.md">learn more</a></sub>

</details>

<details><summary><b>When does speculative decoding speed things up, and why not in the flagship's browser engine?</b></summary>

> When checking k guesses in one pass costs about the same as one token, as on a graphics card where reading the weights dominates. In JavaScript on one core the arithmetic dominates, so checking 5 tokens costs about 5 times one, and the draft's work is pure overhead. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/advanced/09-the-flagship.md">learn more</a></sub>

</details>

<details><summary><b>What extra work does speculative decoding need with a recurrent or hybrid model?</b></summary>

> Rollback: when a guess is rejected, the KV cache drops the rejected tokens, and every recurrence block must restore its state from before them. So the state is saved after every token. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/advanced/09-the-flagship.md">learn more</a></sub>

</details>

<details><summary><b>Why does a distilled draft agree with the flagship more often than a draft trained on the text?</b></summary>

> It learns the flagship's whole set of odds for every next token, not just the one token that came next. The odds also say which other tokens were nearly as likely, so the student copies the teacher's habits. Ours: 56% same top token instead of 50%, and a better held-out loss too. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/advanced/09-the-flagship.md">learn more</a></sub>

</details>

<details><summary><b>What made the flagship about 6 times faster in the browser?</b></summary>

> A small hand-written WebAssembly SIMD kernel for the matrix multiplies: one instruction handles 4 numbers, and the 8-bit weights are turned into floats 16 at a time. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/advanced/09-the-flagship.md">learn more</a></sub>

</details>

<details><summary><b>How does the work-efficient (Blelloch) scan avoid the doubling scan's extra arithmetic?</b></summary>

> It walks a tree over the positions: up, each node joins its two halves; down, each node hands its left half everything before it, and its right half everything before it then the left half. 2 log2(T) rounds, about 4 times the loop's arithmetic at any length. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/advanced/08-other-model-families.md">learn more</a></sub>

</details>

<details><summary><b>The flagship memorised the eight novels at 9,000 steps. What was the fix, and how was it tested fairly?</b></summary>

> More text: 26 more public-domain novels, 7 times the training tokens. It was tested on exactly the same held-out paragraphs of the eight novels, and books already among the eight were left out so no held-out paragraph could leak into training. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/advanced/09-the-flagship.md">learn more</a></sub>

</details>

<details><summary><b>Fine-tuned on questions alone, the flagship's held-out loss rose from 2.844 to 3.474. What fixed it?</b></summary>

> Replay: mixing an ordinary next-token step between question steps. Held-out loss stayed at 2.875 and the answers were as good (80% against 81%). Without it, the model forgets much of what pretraining built (catastrophic forgetting). &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/advanced/09-the-flagship.md">learn more</a></sub>

</details>

<details><summary><b>Why did keeping running sums in an array slow the WebAssembly kernel down?</b></summary>

> An array indexed by a number known only at run time lives in memory, so every add is a load and a store. Fixed tiles of 4, 2 or 1 tokens keep each sum in a register: one token went from 1.39 to 0.65 ms. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/advanced/09-the-flagship.md">learn more</a></sub>

</details>

<details><summary><b>Why does speculative decoding not pay for the flagship on a CPU, even with fast batched checking?</b></summary>

> Its 4.8 MB of 8-bit weights fit in the processor's cache, so the arithmetic, not memory, sets the speed: checking 3 tokens costs nearly 3 times one. A round would need almost all guesses right to break even. On a graphics card with a large model, reading the weights dominates and the trick pays. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/advanced/09-the-flagship.md">learn more</a></sub>

</details>

<details><summary><b>The fine-tuned flagship named the speaker of a passage with a name it had never read as a character from Anna Karenina. What does that show?</b></summary>

> It partly recalls names it knows instead of copying the one in the prompt. Copying exactly is attention's job; a small model leans on memory. Real chat models feel the same pull between reading the prompt and recalling training. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/advanced/09-the-flagship.md">learn more</a></sub>

</details>

<details><summary><b>Fine-tuned to answer "who is speaking?", the flagship gets the first token of a name it has never read right almost every time, but often not the whole name. What is it doing?</b></summary>

> Copying the first piece, then recalling the rest: it finishes the name as one it knows (Mrs. Plymdale becomes Mrs. Prince). The famous names in the books hide this, so the test also swaps and invents names. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/advanced/09-the-flagship.md">learn more</a></sub>

</details>

<details><summary><b>Trained on made-up names plus a copying drill, the chat model named 83% of made-up speakers but only 13% of real ones. Why?</b></summary>

> Shortcut learning: it learned what the training names looked like (consonant, vowel, consonant...) and spelled real names that way (Mrs. Bulstrode became Mrs. Bululat). Mixing real, swapped and made-up names in equal parts closed most of the shortcut. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/advanced/09-the-flagship.md">learn more</a></sub>

</details>

<details><summary><b>What is the copy probe, and what did the base flagship score?</b></summary>

> A made-up name appears once in plain text, then starts again; the score is the share of its later tokens predicted right. The base flagship scored 4% (it wrote "William" for a name starting with W). After the copying drill: up to 61%. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/advanced/09-the-flagship.md">learn more</a></sub>

</details>

<details><summary><b>How does the browser run the chat model without downloading a second 4.8 MB flagship?</b></summary>

> A LoRA add-on: 1.8 MB of A and B matrices (rank 32, 16-bit floats). The browser adds A times B to each 8-bit weight matrix and rounds to 8 bits again. It still answers 89% of real-name passages right. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/advanced/09-the-flagship.md">learn more</a></sub>

</details>

<details><summary><b>LoRA only trains A and B, but the model's backward pass computes the gradient of each full matrix W. How do you get A's and B's gradients from it?</b></summary>

> By the chain rule, with W = W0 + A times B: the gradient for A is (gradient of W) times B transposed, and for B it is A transposed times (gradient of W). No new backward pass is needed. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/tree/main/transparent_transformer/lora.py">learn more</a></sub>

</details>

<details><summary><b>Training the chat add-on twice as long raised made-up names from 32% to 86%, but the copy probe in plain text fell from 61% to 29%. What does that say?</b></summary>

> The skill narrowed to the format it practised: better at copying inside a "who is speaking?" question, worse at copying anywhere else. What a model learns is tied to how it was trained. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/advanced/09-the-flagship.md">learn more</a></sub>

</details>

<details><summary><b>A copying drill mixed into the flagship's pretraining (every fourth step) left the copy probe at 5%. What did it learn instead?</b></summary>

> To copy lists: it predicted 46% of the repeated lists right, against 30% before. Copying names in a story only came when the questions made it pay. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/advanced/09-the-flagship.md">learn more</a></sub>

</details>

<details><summary><b>In pretraining, a drill of repeated lists left the copy probe at 5%, but a drill of book passages with a made-up name that comes back raised it to 24%. Why the difference?</b></summary>

> Practice transfers best when it looks like the test. The probe asks the model to copy a new name in ordinary prose; the story drill practises exactly that, the list drill only lists. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/advanced/09-the-flagship.md">learn more</a></sub>

</details>

<details><summary><b>Adding the story drill to the chat training lifted the copy probe to 99%. Why does the lab still use the add-on without it?</b></summary>

> It cost more: held-out loss on ordinary text rose to 3.030 against 2.896, and it named fewer swapped speakers (86% against 98%). In a small model, general copying and the asked-for task pull against each other. &nbsp;<sub><a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/advanced/09-the-flagship.md">learn more</a></sub>

</details>

<p align="right"><a href="https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/flashcards.html#scale-it-up">study this deck with flip cards →</a></p>
