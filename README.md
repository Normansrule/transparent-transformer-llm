<a href="https://Normansrule.github.io/transparent-transformer-llm/intro.html"><img src="assets/intro.gif" width="100%" alt="32-second animation of the real model answering 'What is Los Angeles like in summer?': the prompt is typed, split into tokens, turned into vectors, passed through two transformer blocks with attention and 256 perceptrons lighting up, scored, and sampled token by token into the answer"></a>

<h1 align="center">transparent-transformer-llm</h1>

<p align="center"><b>A complete language model you can see straight through, and train yourself.</b><br>
Every stage visual. Every gradient written by hand. Every equation checked against the code.</p>

<p align="center">
<a href="https://Normansrule.github.io/transparent-transformer-llm/app.html"><img src="https://img.shields.io/badge/🖥️%20open-the%20studio-FF6F61?style=for-the-badge" alt="open the studio"></a>
<a href="stages/01_input/"><img src="https://img.shields.io/badge/▶%20start-lesson%201-6FE3B4?style=for-the-badge" alt="start lesson 1"></a>
<a href="https://Normansrule.github.io/transparent-transformer-llm/train.html"><img src="https://img.shields.io/badge/🏋️%20train-your%20own%20model-FFB238?style=for-the-badge" alt="train your own model"></a>
<a href="math/"><img src="https://img.shields.io/badge/📐%20do-the%20math-C9A7FF?style=for-the-badge" alt="do the math"></a>
</p>

## 🧭 How to learn with it

Five steps, from "what is this?" to "how does ChatGPT do it?". Each has a tool in the [studio](https://Normansrule.github.io/transparent-transformer-llm/app.html) (works offline, installable) and pages here on GitHub.

| | step | in the studio | on GitHub |
|:-:|---|---|---|
| 1 | **See it work.** Type a question and watch every stage turn it into an answer. | [🧪 classroom](https://Normansrule.github.io/transparent-transformer-llm/) · [🕸️ inside the network](https://Normansrule.github.io/transparent-transformer-llm/network.html) | [the 12 lessons](#the-course) · [🟢 start here](START_HERE.md) |
| 2 | **Do the math.** Every equation, derived, with sliders and 3D surfaces to build intuition. | [📐 math lab](https://Normansrule.github.io/transparent-transformer-llm/math.html) · [🧊 3D lab](https://Normansrule.github.io/transparent-transformer-llm/3d.html) | [6 math chapters](math/) |
| 3 | **Build it.** Train a transformer from scratch on your own text, and see one training step worked out by hand. | [🏋️ train your own](https://Normansrule.github.io/transparent-transformer-llm/train.html) | [10 exercises](classroom/) |
| 4 | **Use it.** Wrap the model in guards, memory and tools, then teach it to write its own tool calls. | [🧰 the harness](https://Normansrule.github.io/transparent-transformer-llm/harness.html) · [🔧 tool use](https://Normansrule.github.io/transparent-transformer-llm/agent.html) | [lessons 11–12](stages/11_harness/) |
| 5 | **Scale it up.** More parameters, the LLaMA-style block, and the tricks that make chat fast, measured. | [📈 advanced lab](https://Normansrule.github.io/transparent-transformer-llm/advanced.html) · [📏 parameters](https://Normansrule.github.io/transparent-transformer-llm/parameters.html) | [advanced track](advanced/) |

## 🎬 One question, start to finish

```text
you   ›  What is Los Angeles like in summer?
model ›  In summer Los Angeles is usually hot and dry. People there often go to the beach.
```

That answer came from **153,344 numbers**. They were trained in this repository in about four minutes, on one laptop processor. There is **no PyTorch and no hidden step**: plain NumPy, every gradient written by hand, and tests that prove the calculus.

<a id="the-course"></a>

## 🗺️ The course: twelve stages, one prompt

| | stage | the question it answers | | stage | the question it answers |
|:-:|---|---|:-:|---|---|
| 1 | [**Input**](stages/01_input/) | what does the computer receive? | 7 | [**Backpropagation**](stages/07_backpropagation/) | how does it learn from a mistake? |
| 2 | [**Tokens**](stages/02_tokenizer/) | how does text become numbers? | 8 | [**Alignment**](stages/08_alignment/) | why does it answer, honestly and safely? |
| 3 | [**Embedding**](stages/03_embedding/) | how can a number mean something? | 9 | [**Sampling**](stages/09_sampling/) | how is one word chosen? |
| 4 | [**Transformer**](stages/04_transformer/) | what is the machine in the middle? | 10 | [**Output**](stages/10_output/) | how does it know when to stop? |
| 5 | [**Attention**](stages/05_attention_closeup/) | how do words look at each other? | 11 | [**Harness**](stages/11_harness/) | what turns a model into an assistant? |
| 6 | [**Pretraining**](stages/06_pretraining/) | where does knowledge come from? | 12 | [**Tool use**](stages/12_tool_use/) | can the model write its own tool calls? |
| 🧠 | [**The perceptron**](perceptron/) | what does one neuron compute? | 📚 | [**Textbooks**](textbooks/) | where is each chapter of *AIMA* and *Learning Deep Learning*? |

Every lesson opens with a **30-second summary**: what goes in, what comes out, the idea, and an everyday comparison. Then it follows the same rhythm: **🎯 predict → 👀 watch → 📖 read → 🧪 try → ✍️ build** one small function, checked automatically. New words are in the [glossary](GLOSSARY.md).

## 🏋️ Train your own model

<a href="https://Normansrule.github.io/transparent-transformer-llm/train.html"><img src="assets/train.png" width="100%" alt="The train page: model settings on the left; on the right the loss falling from random guessing, the learning-rate schedule, the gradient length, a sample of what the model writes, and one training step worked out by hand"></a>

Pick text (the weather corpus or your own), a model size and a number of steps, and press train. The page shows the loss falling and what the model writes as it learns. It also works out **one real training step by hand**: the probabilities, the loss $`-\ln p`$, the gradient $`p - 1`$ on each score, and the AdamW update of one weight, with the actual numbers. Press **✏️ work it out yourself** to hide the answers and calculate them, then look **inside your model**: its attention patterns and which words it has learned are alike.

Four one-click **experiments** let you guess first, then see what goes wrong. Try training on a tiny slice of text, a learning rate 30 times too high or too low, or one block instead of two. Your previous run stays on the chart in grey for comparison.

| where | engine | the lesson model (153,344 numbers, 1,500 steps) |
|---|---|---|
| 🌐 [the website](https://Normansrule.github.io/transparent-transformer-llm/train.html) or the desktop app | JavaScript, in your browser, on up to 8 threads | about 5 to 15 minutes, depending on the computer; the quick preset under a minute |
| 🐍 `python app.py` | the repository's NumPy code | about 3 minutes, and it repeats the shipped model's training run exactly |

Both engines do the same arithmetic: [`tests/test_trainer_js.py`](tests/test_trainer_js.py) checks the JavaScript tokenizer, loss, every gradient and three AdamW steps against the Python code. Save your model and open it in Python with `python tools/import_browser_model.py my-model.json`.

## 📐 Do the math

<table><tr>
<td width="50%"><a href="https://Normansrule.github.io/transparent-transformer-llm/3d.html#descent"><img src="assets/descent3d.gif" alt="A 3D valley-shaped loss surface: plain gradient descent (red) zig-zags from wall to wall, momentum (amber) swings wide, Adam (green) runs along the floor"></a></td>
<td width="50%"><a href="https://Normansrule.github.io/transparent-transformer-llm/3d.html#landscape"><img src="assets/landscape3d.gif" alt="This model's real loss landscape on the plane of its training path: a ball travels from the random starting weights down into the basin of the shipped model"></a></td>
</tr><tr>
<td><sub>Gradient descent in 3D: click any point to see the downhill arrow, the tangent plane and the contour it crosses at right angles.</sub></td>
<td><sub>This model's real loss landscape: its training path from loss 6.66 to 0.39. Also a <a href="assets/3d/loss_landscape.stl">3D-printable file</a>.</sub></td>
</tr></table>

| chapter | you will be able to derive |
|---|---|
| [1 · The perceptron](math/01-perceptron.md) | the update rule, why it always converges, why XOR needs two layers |
| [2 · Gradient descent](math/02-gradient-descent.md) | the largest safe step $`2/\lambda_{\max}`$, momentum, Adam's bias correction, this model's AdamW |
| [3 · Softmax and cross-entropy](math/03-softmax-and-cross-entropy.md) | why the gradient on the scores is $`\mathbf{p} - \mathbf{e}_y`$; temperature, top-k, top-p |
| [4 · Backpropagation through the transformer](math/04-backprop-through-the-transformer.md) | the backward pass of every layer, the exact parameter count, the 6 × parameters × tokens rule |
| [5 · Alignment](math/05-alignment-math.md) | Direct Preference Optimization (DPO) from first principles |
| [6 · LoRA and quantization](math/06-efficiency-math.md) | low-rank updates and rounding error |

[`math/verify.py`](math/verify.py) re-checks all 28 claims against the code. For the same ideas seen from physics, statistics, neuroscience and history, see [🔭 many angles](angles/).

## 🧰 From model to assistant

<img src="assets/agent_tricks.svg" width="100%" alt="The same model passes 38% of 45 test questions bare and 91% with every harness trick on; heat map per category">

**Same weights, 38% → 91%**, just by improving the software around the model: guards, memory, a normalizer, a router and a live weather tool. Every trick has an on/off switch on the [live harness page](https://Normansrule.github.io/transparent-transformer-llm/harness.html). [Lesson 11 →](stages/11_harness/)

Then the model takes over the router's job. We fine-tune it on tool calls, following the CSC 411/511 GPT-2 agent project. Now it writes `<tool>weather Tokyo</tool>` itself: **well-formed tool calls go from 0% to 97%**, with the same 153,344 parameters and no loss of safety. Copying unseen names stays hard (59% right arguments) until a one-line argument check lifts it to 97%. The checkpoints run behind Ollama's `/api/generate` (`python -m transparent_transformer.serve`), and the [tool-use page](https://Normansrule.github.io/transparent-transformer-llm/agent.html) runs the agent in your browser. [Lesson 12 →](stages/12_tool_use/)

## 📈 Scale it up: toward ChatGPT-class design

The same recipe at six sizes, 39 thousand to 2.8 million parameters. On eight public-domain novels (1.8 million tokens), every step up helps (held-out loss 4.00 → 3.19) and nothing is memorised. On the small, repetitive weather text, size buys nothing at all. **More parameters pay off only with more data**, which is why frontier models train on trillions of tokens. Then the parts that changed after GPT-2, measured the same way:

| chapter | what you see, measured |
|---|---|
| [1 · More parameters](advanced/01-more-parameters.md) | six sizes, 39 thousand to 2.8 million parameters, on a small text and on 40 times more: when bigger helps and when it only memorises |
| [2 · The modern block](advanced/02-the-modern-block.md) | GPT-2 → LLaMA style (RMSNorm, RoPE, SwiGLU, grouped-query attention), one change at a time, every gradient by hand: same size, held-out loss 3.526 → 3.338, more than making the model 2.7 times bigger; RoPE the biggest single gain |
| [3 · The KV cache](advanced/03-kv-cache.md) | identical tokens with 1,425 → 53 tokens of work, about 7 times faster; why the cache, not the weights, limits how many users fit on a GPU |
| [4 · Speculative decoding](advanced/04-speculative-decoding.md) | a small draft writes for a bigger model: identical text, about 10 big-model passes instead of 40, up to 1.7 times faster |
| [5 · From this model to ChatGPT](advanced/05-from-this-model-to-chatgpt.md) | every stage, side by side with published numbers for GPT-3, LLaMA 3 and ChatGPT |
| [6 · Mixture of experts](advanced/06-mixture-of-experts.md) | 4 expert MLPs per block and a router, built by hand: 2 experts per token match a dense model 2.5 times the size at 60% of the work; the experts specialise on their own; and a gating trap we found by measuring |
| [7 · Long context](advanced/07-long-context.md) | trained on 64 tokens, reading 256: loss 4.73 far past the window, 3.40 after position interpolation and a 200-step fine-tune |
| [8 · Other model families](advanced/08-other-model-families.md) | an RNN, an LSTM and a Mamba-like gated recurrence, each built by hand at the same size, against two transformers and simple count tables: who wins, at what memory cost, and why chat models still use attention |
| [9 · The flagship](advanced/09-the-flagship.md) | the biggest model here: 4.7 million parameters, attention and recurrence mixed, checked against an all-attention rival and a scaling curve, trained three times longer, running in your browser in under a millisecond per token (a WebAssembly kernel), and answering "who is speaking?" there too, with a 1.8 MB LoRA add-on |

Try them in the [📈 advanced lab](https://Normansrule.github.io/transparent-transformer-llm/advanced.html). You can rotate RoPE, size a KV cache, watch speculative decoding, see what each expert learned and compare model families. Size any model from GPT-2 to Mixtral in the [📏 parameters explorer](https://Normansrule.github.io/transparent-transformer-llm/parameters.html).

## 🔬 Go deeper

| topic | what it shows, measured on this model |
|---|---|
| [**Alignment, four ways**](stages/08_alignment/#8d-learning-from-its-own-answers) | self-improvement against a written constitution (refusals 60% → 80%), distillation, a reward model (97% on held-out pairs) and RLHF with and without a KL leash |
| [**Looking inside**](interpretability/) | causal tracing finds where a city's facts travel; a sparse autoencoder turns 256 tangled neurons into 512 readable features |
| [**Making it cheaper**](efficiency/) | LoRA trains 5% of the weights; 4-bit quantization is one-seventh the size for about 0.01 more loss |
| [**Many angles**](angles/) | twelve ideas through physics, statistics, neuroscience, linguistics, hardware, history and the critics, with 193 references |
| [**Textbooks**](textbooks/) | every chapter of *AIMA* (4th edition) and Ekman's *Learning Deep Learning* mapped to a lesson or lab; new for the map: an n-gram baseline (5-gram loss 0.59 vs the transformer's 0.35) and beam search |
| [**Understand the why**](understand/) | eight frames: what AI is, agents, coding agents, history, minds and machines, AI at work, new architectures, Claude and ChatGPT |
| [**Parameters**](https://Normansrule.github.io/transparent-transformer-llm/parameters.html) | build any transformer with sliders; GPT-2 and GPT-3 reproduced to the digit |
| [**Flashcards**](flashcards/) | 292 cards in 19 decks: flip them online, read them here, or import them into Anki |
| [**Field trip**](scrape/) | scrape real weather data for 160 cities and train a model three times bigger |

<details>
<summary><h2>🛠️ Run it yourself</h2></summary>

Ubuntu or Windows Subsystem for Linux (WSL). No graphics card, no PyTorch; the trained weights ship with the repository.

```bash
git clone https://github.com/Normansrule/transparent-transformer-llm.git && cd transparent-transformer-llm
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python app.py                                      # the studio on this computer, with the fast Python training engine
python -m transparent_transformer.trace "What is Los Angeles like in summer?"   # every stage, in the terminal
python chat.py                                     # talk to it
python -m transparent_transformer.serve            # every checkpoint behind Ollama's /api/generate
python classroom/check.py                          # grade your exercises
python -m pytest -q                                # prove the hand-written calculus
make help                                          # every other command, one line each
```

Rebuild from nothing with `make train` (about 4 minutes), then `make classroom` to regenerate every page, diagram, notebook and flashcard. The desktop app's installers are on the [Releases page](https://github.com/Normansrule/transparent-transformer-llm/releases) ([details](desktop/)).

</details>

<details>
<summary><h2>📂 Map of the repository</h2></summary>

```
transparent-transformer-llm/
├── START_HERE.md            the lesson plan
├── ROADMAP.md               what changed each round, and what is next
├── stages/                  12 lessons: README.md (visual page) + run.py (live demo) each
├── transparent_transformer/ the model, one short file per idea; train_job.py trains it for the studio
├── math/                    6 chapters deriving every equation, and verify.py that checks them
├── angles/                  12 ideas through 16 lenses, 193 references, measure.py that checks the numbers
├── classroom/               ten exercises, the grader, solutions, quiz bank
├── docs/                    the studio and website: every interactive tool; trainer.js trains in the browser
├── desktop/                 the desktop app (Electron); installers built by GitHub Actions
├── advanced/                scale it up: more parameters, the modern block, the KV cache, speculative decoding, ChatGPT
├── textbooks/               AIMA and Learning Deep Learning, chapter by chapter, mapped to the repository
├── understand/  perceptron/  interpretability/  efficiency/  scrape/   the side trips
├── flashcards/              292 cards: cards.json (source), README.md (on GitHub), anki/ (import files)
├── notebooks/               one executed notebook per lesson
├── assets/                  every diagram and animation, generated from real numbers; 3d/ holds the printable landscape
├── tools/                   the generators, and import_browser_model.py for models trained in the studio
└── tests/                   every gradient, every derived equation, the browser trainer against Python, the harness, the app
```

</details>

## 🛣️ What's next

The [roadmap](ROADMAP.md) lists what changed in each round and the next steps, each with a clear "done when".

## 📚 Credits

- Stuart Russell and Peter Norvig, *Artificial Intelligence: A Modern Approach*, 4th edition; Magnus Ekman, *Learning Deep Learning* (both Pearson; see [textbooks](textbooks/)); the CSU Dominguez Hills CSC 411/511 project *Adapting a Language Model for Agentic Tool Use*; Sebastian Raschka, [*Build a Large Language Model (From Scratch)*](https://github.com/rasbt/LLMs-from-scratch) and [*Components of a Coding Agent*](https://magazine.sebastianraschka.com/p/components-of-a-coding-agent).
- Andrej Karpathy, [nanoGPT](https://github.com/karpathy/nanoGPT); 3Blue1Brown, [*Neural networks*](https://www.3blue1brown.com/topics/neural-networks); Vaswani et al., [*Attention Is All You Need*](https://arxiv.org/abs/1706.03762).
- Weather data: [Open-Meteo](https://open-meteo.com) (CC BY 4.0). Text: Wikipedia (CC BY-SA 4.0). three.js and KaTeX (MIT), bundled for offline use.

<p align="center"><sub>MIT licence. Built to be taught from: fork it, change it, measure what you changed.</sub></p>
