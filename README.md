<a href="https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/intro.html"><img src="assets/intro.gif" width="100%" alt="32-second animation of the real model answering 'What is Los Angeles like in summer?': the prompt is typed, split into tokens, turned into vectors, passed through two transformer blocks with attention and 256 perceptrons lighting up, scored, and sampled token by token into the answer"></a>

<h1 align="center">transparent-transformer-llm</h1>

<p align="center"><b>A complete language model you can see straight through, and train yourself.</b><br>
Every stage visual. Every gradient written by hand. Every equation checked against the code.</p>

<p align="center">
<a href="https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/app.html"><img src="https://img.shields.io/badge/🖥️%20open-the%20studio-FF6F61?style=for-the-badge" alt="open the studio"></a>
<a href="stages/01_input/"><img src="https://img.shields.io/badge/▶%20start-lesson%201-6FE3B4?style=for-the-badge" alt="start lesson 1"></a>
<a href="https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/train.html"><img src="https://img.shields.io/badge/🏋️%20train-your%20own%20model-FFB238?style=for-the-badge" alt="train your own model"></a>
<a href="math/"><img src="https://img.shields.io/badge/📐%20do-the%20math-C9A7FF?style=for-the-badge" alt="do the math"></a>
</p>

## 🧭 How to learn with it

Five steps, from "what is this?" to "how does ChatGPT do it?". Each has a tool in the [studio](https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/app.html) (works offline, installable) and pages here on GitHub.

| | step | in the studio | on GitHub |
|:-:|---|---|---|
| 1 | **See it work.** Type a question and watch every stage turn it into an answer. | [🧪 classroom](https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/) · [🕸️ inside the network](https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/network.html) | [the 12 lessons](#the-course) · [🟢 start here](START_HERE.md) |
| 2 | **Do the math.** Every equation, derived, with sliders and 3D surfaces to build intuition. | [📐 math lab](https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/math.html) · [🧊 3D lab](https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/3d.html) | [6 math chapters](math/) |
| 3 | **Build it.** Train a transformer from scratch on your own text, and see one training step worked out by hand. | [🏋️ train your own](https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/train.html) | [10 exercises](classroom/) |
| 4 | **Use it.** Wrap the model in guards, memory and tools, then teach it to write its own tool calls. | [🧰 the harness](https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/harness.html) · [🔧 tool use](https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/agent.html) | [lessons 11–12](stages/11_harness/) |
| 5 | **Scale it up.** More parameters, the LLaMA-style block, and the tricks that make chat fast, measured. | [📈 advanced lab](https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/advanced.html) · [📏 parameters](https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/parameters.html) | [advanced track](advanced/) |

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

<a href="https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/train.html"><img src="assets/train.png" width="100%" alt="The train page: model settings on the left; on the right the loss falling from random guessing, the learning-rate schedule, the gradient length, a sample of what the model writes, and one training step worked out by hand"></a>

Pick text (the weather corpus or your own), a model size and a number of steps, and press train. The page shows the loss falling and what the model writes as it learns. It also works out **one real training step by hand**: the probabilities, the loss $`-\ln p`$, the gradient $`p - 1`$ on each score, and the AdamW update of one weight, with the actual numbers. Press **✏️ work it out yourself** to hide the answers and calculate them, then look **inside your model**: its attention patterns and which words it has learned are alike.

Four one-click **experiments** let you guess first, then see what goes wrong. Try training on a tiny slice of text, a learning rate 30 times too high or too low, or one block instead of two. Your previous run stays on the chart in grey for comparison.

| where | engine | the lesson model (153,344 numbers, 1,500 steps) |
|---|---|---|
| 🌐 [the website](https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/train.html) or the desktop app | JavaScript, in your browser, on up to 8 threads | about 5 to 15 minutes, depending on the computer; the quick preset under a minute |
| 🐍 `python app.py` | the repository's NumPy code | about 3 minutes, and it repeats the shipped model's training run exactly |

Both engines do the same arithmetic: [`tests/test_trainer_js.py`](tests/test_trainer_js.py) checks the JavaScript tokenizer, loss, every gradient and three AdamW steps against the Python code. Save your model and open it in Python with `python tools/import_browser_model.py my-model.json`.

## 📐 Do the math

<table><tr>
<td width="50%"><a href="https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/3d.html#descent"><img src="assets/descent3d.gif" alt="A 3D valley-shaped loss surface: plain gradient descent (red) zig-zags from wall to wall, momentum (amber) swings wide, Adam (green) runs along the floor"></a></td>
<td width="50%"><a href="https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/3d.html#landscape"><img src="assets/landscape3d.gif" alt="This model's real loss landscape on the plane of its training path: a ball travels from the random starting weights down into the basin of the shipped model"></a></td>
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

**Same weights, 38% → 91%**, just by improving the software around the model: guards, memory, a normalizer, a router and a live weather tool. Every trick has an on/off switch on the [live harness page](https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/harness.html). [Lesson 11 →](stages/11_harness/)

Then the model takes over the router's job. We fine-tune it on tool calls, following the CSC 411/511 GPT-2 agent project. Now it writes `<tool>weather Tokyo</tool>` itself: **well-formed tool calls go from 0% to 97%**, with the same 153,344 parameters and no loss of safety. Copying unseen names stays hard (59% right arguments) until a one-line argument check lifts it to 97%. The checkpoints run behind Ollama's `/api/generate` (`python -m transparent_transformer.serve`), and the [tool-use page](https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/agent.html) runs the agent in your browser. [Lesson 12 →](stages/12_tool_use/)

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

Try them in the [📈 advanced lab](https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/advanced.html). You can rotate RoPE, size a KV cache, watch speculative decoding, see what each expert learned and compare model families. Size any model from GPT-2 to Mixtral in the [📏 parameters explorer](https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/parameters.html).

## 🦙 Run a real 1–2B model, see every step

The lesson model answers weather questions. Open models such as SmolLM2-1.7B, Qwen2.5-1.5B, Qwen3-1.7B and Llama 3.2 1B answer questions of fact and logic. They use the same equations, four modern parts (RMSNorm, RoPE, SwiGLU, grouped-query attention) and about ten thousand times the numbers. [`open_model.py`](transparent_transformer/open_model.py) runs them in plain NumPy. Its tokenizer is written from scratch too ([`hf_tokenizer.py`](transparent_transformer/hf_tokenizer.py)). A test checks scores, the KV cache and whole answers against Hugging Face `transformers`.

```bash
pip install numpy regex jinja2
python -m transparent_transformer.open_model fetch HuggingFaceTB/SmolLM2-1.7B-Instruct      # 3.4 GB, into models/
python -m transparent_transformer.open_model ask SmolLM2-1.7B-Instruct "Why is the sky blue?"
python -m transparent_transformer.open_model chat SmolLM2-1.7B-Instruct                    # a conversation
python -m transparent_transformer.open_model trace SmolLM2-1.7B-Instruct "If Ann is taller than Bo and Bo is taller than Cy, who is shortest?"
cd docs && python -m http.server 8000                                                       # then open /concepts/steps.html
```

`trace` saves the real numbers and every worked step in `docs/traces/<model>/`. The [step-by-step page](https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/concepts/steps.html) and the [Scale page](https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/concepts/scale.html) open it. A 1.7B model gives about 2 to 3 tokens a second on a normal laptop. It needs 6.9 GB of memory, or 3.4 GB with `--lowmem`. Llama 3.2 is gated: accept its licence on Hugging Face, then set `HF_TOKEN`.

### Finish my sentence: a fast real model in the course

For quick answers, use the smaller SmolLM2-360M-Instruct (362 million parameters, about 720 MB). The same NumPy code runs it behind a small server on your own computer. The [Finish my sentence](docs/learn/complete.html) lesson then completes your sentences and answers your questions. Every word is shown with its chance and the five words that nearly won.

```bash
python -m transparent_transformer.open_model fetch HuggingFaceTB/SmolLM2-360M-Instruct    # once, about 720 MB
python -m transparent_transformer.complete serve                                          # http://127.0.0.1:8765
python -m transparent_transformer.complete ask "Why is the sky blue?"                     # or in the terminal
```

The server only listens on your own computer. On the 4-core build machine, a model of this exact shape runs at about 18 tokens a second. Without the server, the lesson falls back to the lesson model and says so.

In Finish my sentence mode, the answer stops at the end of the sentence, so you get one clean sentence instead of a ramble. Untick the box to let it run on. In the terminal, add `--sentence` to `ask`.

Curved lines show where each new word looked. They run back to the four earlier words it paid most attention to. The first word is left out of the lines, because models like this park spare attention there. For better answers, you can also serve the larger SmolLM2-1.7B-Instruct (about 3.4 GB). Then a Model switch lets you pick the quick one or the better one:

```bash
python -m transparent_transformer.open_model fetch HuggingFaceTB/SmolLM2-1.7B-Instruct
python -m transparent_transformer.complete serve --model models/SmolLM2-360M-Instruct --model models/SmolLM2-1.7B-Instruct --lowmem
```

The larger model should run about five times slower. That is an estimate from its size; we could not time it here.

## 🧱 Build your own agent, no code

The [Agent Workshop](https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/concepts/workshop.html) walks the whole process a lab follows, in eight benches, in your browser. Choose what the agent is for. Collect data: the course's starter text, Wikipedia pages your browser fetches through the official API, or your own text. Clean it, with every step shown. Train a tokenizer. Pretrain a small transformer and watch its loss fall. Fine-tune it to answer and to call a live weather tool. Test it on questions it never saw. Then talk to it and download it with a model card.

One button builds the starter agent for you. At first, a small agent trained from scratch copied the tool's weather reading only 14% of the time. Two changes fixed that: a fresh reading each time a weather example comes round, so there is nothing to memorise, and a copy drill in pretraining. A lesson-size model trained that way copied 100% of new readings. It got 88% word overlap on new questions and wrote a tool call 93% of the time. The Test bench shows every recipe we measured. A one-rule harness check from lesson 12 fixes place names the model misspells.

## 🦎 A field guide to the species behind agents

The new [Recall](docs/learn/recall.html) lesson starts here. Five designs of one small model race to look up what they just read. Attention keeps every word and recalls all 48 pairs. Designs with a fixed memory recall far fewer. You can replay the race, and your browser reruns one result to check it.

The [field guide](https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/concepts/species.html) sets the transformer beside the designs that compete with it or work around it. It covers linear attention, Mamba, RWKV, xLSTM, hybrids, mixtures of experts, diffusion language models, retrieval and test-time memory. It also covers designs that are not language models at all: planners, reinforcement learning, world models and neurosymbolic systems. Each card gives the defining equation, the memory and work per token, strengths and weak spots for an agent, where you meet it, and the first paper.

It includes a race you can rerun in your browser. Five mixers of the same size learn to look up values in a list of key-value pairs, which is what an agent does with a tool result. With 48 pairs, attention got 100% right, linear attention 61% and a Mamba-style state space model 24%. A hybrid with one attention block got 100%. Attention that sees only the last 16 tokens got 19%. The race runs on automatic differentiation written for the course ([`grad.js`](docs/concepts/grad.js)). A test checks every gradient against finite differences.

## 🔬 Go deeper

| topic | what it shows, measured on this model |
|---|---|
| [**Alignment, four ways**](stages/08_alignment/#8d-learning-from-its-own-answers) | self-improvement against a written constitution (refusals 60% → 80%), distillation, a reward model (97% on held-out pairs) and RLHF with and without a KL leash |
| [**Looking inside**](interpretability/) | causal tracing finds where a city's facts travel; a sparse autoencoder turns 256 tangled neurons into 512 readable features. The [Look inside lesson](docs/learn/inside.html) reruns every patch in your browser. |
| [**Making it cheaper**](efficiency/) | LoRA trains 5% of the weights; 4-bit quantization is one-seventh the size for about 0.01 more loss |
| [**Many angles**](angles/) | twelve ideas through physics, statistics, neuroscience, linguistics, hardware, history and the critics, with 193 references |
| [**Textbooks**](textbooks/) | every chapter of *AIMA* (4th edition) and Ekman's *Learning Deep Learning* mapped to a lesson or lab; new for the map: an n-gram baseline (5-gram loss 0.59 vs the transformer's 0.35) and beam search |
| [**Understand the why**](understand/) | eight frames: what AI is, agents, coding agents, history, minds and machines, AI at work, new architectures, Claude and ChatGPT |
| [**Parameters**](https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/parameters.html) | build any transformer with sliders; GPT-2 and GPT-3 reproduced to the digit |
| [**Flashcards**](flashcards/) | 292 cards in 19 decks: flip them online, read them here, or import them into Anki |
| [**Field trip**](scrape/) | scrape real weather data for 160 cities and train a model three times bigger |

<details>
<summary><h2>🛠️ Run it yourself</h2></summary>

Ubuntu or Windows Subsystem for Linux (WSL). No graphics card, no PyTorch; the trained weights ship with the repository.

```bash
git clone https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm.git && cd transparent-transformer-llm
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

Rebuild from nothing with `make train` (about 4 minutes), then `make classroom` to regenerate every page, diagram, notebook and flashcard. The desktop app's installers are on the [Releases page](https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/releases) ([details](desktop/)).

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
├── models/                  open 1–2B weights you download with open_model.py fetch (not in git)
├── tools/                   the generators, and import_browser_model.py for models trained in the studio
└── tests/                   every gradient, every derived equation, the browser trainer against Python, the harness, the app
```

</details>

## 🧠 Start here: neurons that learn logic

The new [course map](docs/learn/index.html) puts every lesson in order, from one neuron to a 1.7 billion parameter model, and keeps your progress. Its first lesson, [neurons that learn logic](docs/learn/gates.html), trains ten small networks for real. One neuron learns AND, OR, NAND and NOR. It can never learn XOR: no straight line splits XOR's 1s from its 0s, so it gets stuck saying 0.5 for every row. Add a hidden layer of two neurons and XOR works. Stack two hidden layers and the network adds two 2-bit numbers. Flip the inputs and watch the signal run through all ten at once. Then retrain any of them in your browser: from the same start, you land on Python's weights to 13 decimal places. Track A, the foundations, uses the lesson model's own numbers. Start with [vectors and the dot product](docs/learn/vectors.html). Then [matrices](docs/learn/matrices.html) shows its first multiply, cell by cell. [Slopes and the chain rule](docs/learn/slopes.html) go through one real neuron. [Softmax](docs/learn/softmax.html) turns its 768 scores into chances. Track B, classic machine learning, uses Fisher's 150 iris flowers in the same format: [linear regression](docs/learn/linreg.html), [the perceptron rule](docs/learn/perceptron-rule.html), [gradient descent](docs/learn/descent.html) on the line's loss bowl, and [overfitting](docs/learn/overfit.html) with polynomials up to degree 9. Track C goes on in the same textbook format: [the multi-layer perceptron on digits](docs/learn/digits.html) (draw a digit, switch neurons off), [backpropagation by hand](docs/learn/bp-hand.html) (every number of one step of the classic 2-2-1 example) and [optimizers](docs/learn/optimizers.html) (plain gradient descent, momentum and Adam from the same 20 starts, re-run in your browser). Two newer lessons walk every number, one step at a time. [A network, step by step](docs/learn/net-steps.html) sends one iris flower through a 4-4-3-3 network. You pick the activation for each hidden layer. Then it does the loss, the backward pass, one gradient descent step, and stochastic gradient descent on small batches. [A tiny language model, step by step](docs/learn/lm-steps.html) does the same for a small transformer. You pick how the text is split: letters, bytes or merged pieces. Then it goes through both blocks, the log chances, the backward pass and a learning step, and decodes the answer back to text.

[![Ten trained networks side by side: one-neuron AND, OR, NAND and NOR, XOR with one neuron stuck at 0.5, XOR and XNOR with a hidden layer, a half adder, a full adder and a 2-bit adder with two hidden layers](docs/learn/img/gates.webp)](docs/learn/gates.html)

## 📖 The LLM pipeline, stage by stage

Track D follows one question, "What is the weather in Los Angeles?", through all 13 stages of the lesson model, in the living textbook's format: seven angles per stage (intuition, picture, math, by hand, code, try it, check). All 13 stages are lessons: [input text](docs/learn/input.html), [tokenization](docs/learn/tokens.html), [embedding](docs/learn/embedding.html), [the transformer](docs/learn/transformer.html), [multi-head attention](docs/learn/heads.html), [the MLP block](docs/learn/mlp.html), [residuals and layer norm](docs/learn/residual.html), [pretraining](docs/learn/pretrain.html), [backpropagation](docs/learn/backprop.html), [alignment](docs/learn/alignment.html), [sampling](docs/learn/sampling.html) and [final output](docs/learn/output.html); [attention](docs/concepts/textbook.html) is the original living textbook. Switch a head, a neuron, the residuals or the norms off and the model reruns in your browser: turn off one head and " I" drops from 88.3% to 51.7%; turn off both MLPs and the model wants to stop at once. [The journey](docs/learn/journey.html) rides the same question through all of it on one page. A robot claw carries the question from station to station. It starts as 35 bytes and ends as "It is 57 degrees and foggy in Los Angeles." On the way you can rebuild the model, look inside a block, and watch the base model learn an answer. Each stage page now has a bar at the top that carries the question on to the next stage.

The two training lessons show how the model got its weights. [Pretraining](docs/learn/pretrain.html) replays the recorded run: 1,536,000 next-token guesses take the loss from 6.67, a uniform guess over 768 tokens, to 0.40 on held-out text, and you can train a fresh model in your browser. [Backpropagation](docs/learn/backprop.html) teaches the real model a new answer with plain gradient descent: loss 7.62, then 3.46 after one step, and the new answer after five, checked against finite differences to 1.4e-7.

[The transformer](docs/learn/transformer.html) puts the parts together and lets you restack them: with no blocks the model repeats one token, with its two blocks swapped the answer falls apart, and with block 1 run twice it still answers. [Alignment](docs/learn/alignment.html) shows the same weights at three moments: the base model rambles, supervised fine-tuning makes it answer (with a made-up temperature), and preference training (DPO) makes it say it cannot see live data. You can score your own pair of answers the way DPO does.

The last stage, [final output](docs/learn/output.html), puts the tool-use model inside a harness with the six parts of a coding agent from Sebastian Raschka's [Components of a Coding Agent](https://magazine.sebastianraschka.com/p/components-of-a-coding-agent): context, a key/value cache, a tool gate, compaction, memory and subagents. With all six on, a four-turn session ("What is the weather in LA right now?", "What about Tokio?", "And in Celsius?", "Is it warmer in Paris or Cairo right now?") gets 4 of 4 answers right. Switch one off and its turn breaks: without memory, "And in Celsius?" comes back as "It is 40 degrees and clear in C." The cache changes no answer but cuts 4,460 positions through the model to 251. Python reference: `python -m transparent_transformer.agent_harness --off memory`.

[![The harness lesson: six switchable parts, the four-turn session and what each part did with one turn](docs/learn/img/harness.webp)](docs/learn/output.html)

[![The multi-head attention lesson: the course sidebar, and four real attention maps for one block](docs/learn/img/track-d.webp)](docs/learn/heads.html)

## 🧪 Where this is going: three directions

The course is growing into a see-through AI and machine learning (ML) academy ([the plan](PRODUCT.md)). Phase 0 built three working concepts on the real lesson model; each opens any tensor in the same Tensor Inspector. [Compare them live](https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/concepts/).

| A · Assembly line | B · Glass transformer | C · Living textbook |
|:-:|:-:|:-:|
| [![Machines in a row drop heatmap crates on a conveyor belt](docs/concepts/img/assembly.webp)](docs/concepts/assembly.html) | [![Four attention maps as glowing cubes in a glass box](docs/concepts/img/glass.webp)](docs/concepts/glass.html) | [![A paper-coloured lesson: attention heatmap and curved lines to the word weather](docs/concepts/img/textbook.webp)](docs/concepts/textbook.html) |
| a blueprint factory with sampler dials | a 3D aurora scroll story, your own sentence | a risograph lesson in five angles |

Two more pages build on them. **[Every step, side by side](docs/concepts/steps.html)** walks all 33 steps from text to the next token, then to the loss. Each step shows the equation, the same equation with your numbers, and the tensor it came from. Each is checked against the model. **[Scale](docs/concepts/scale.html)** puts the lesson model beside 1–2B open models: their sizes, where the weights sit, the four parts that change, and how to run one. The [Scale lesson](docs/learn/scale.html) teaches the same in the course's textbook format, and [Count any transformer](docs/learn/count.html) counts GPT-2, Llama, Mistral, Qwen and Mixtral to the digit. [Frontier designs](docs/learn/frontier.html) shows three ideas from today's big models. A tiny model guesses ahead and the big one checks its guesses. Experts share the work, and a model learns to read past its training length. [Reasoning models](docs/learn/reasoning.html) shows why thinking out loud helps. Two small models learn the same task. The one that writes its working gets it right every time, and the one that must answer at once only guesses. [Learning to think](docs/learn/think.html) teaches a model to think with a reward alone, as DeepSeek-R1 learned. The model writes eight answers to each list and is told only which were right. Within fifty steps, every answer writes its working. [Test-time compute](docs/learn/testtime.html) lets a model try each question many times. A vote, or a checker that tests each step, picks the answer. One try is right 79% of the time, and a vote of 31 tries 99%. [Distillation](docs/learn/distill.html) shows how small models learn to reason from a big one. Two students a quarter of the size read the thinking model's answers. The one that copies the working gets every list right, and the one that copies only answers guesses. [Process reward models](docs/learn/prm.html) trains a judge that marks every step of another model's working. A judge that has seen planted mistakes picks a right answer every time. One that has seen only the writer's own mistakes gets fooled more as it picks from more tries. [Latent attention](docs/learn/latent.html) shrinks what the model must remember for each word, as DeepSeek-V2 does. With a quarter of the memory, most answers stay the same. [Multi-token prediction](docs/learn/mtp.html) gives a model a second head that guesses the word after next, as DeepSeek-V3 does. The model checks each guess and keeps it only if it agrees. It writes the same text in fewer steps. [State-space hybrids](docs/learn/hybrid.html) mixes a few attention layers into a stack of layers with a fixed memory, as Jamba and Qwen3-Next do. A model with no attention forgets most facts it read. One attention layer in four is enough to recall every one. [Gated DeltaNet](docs/learn/delta.html) shows the main layer of Qwen3-Next. Its memory stays the same size, but it fixes what it holds for a key instead of piling new values on top. [Keys that change](docs/learn/updates.html) asks the question that matters for it: what if a key comes back with a new value? Adding keeps the old value in memory, so linear attention often gives an old answer. The overwriting layer gives the new one far more often. [Gated attention](docs/learn/gated.html) adds the gate Qwen3-Next puts on its attention. Each head's output is multiplied by a number between 0 and 1 before it moves on. You can watch the gates open and close word by word. At this small size the gate makes no clear gain, and the page says so.

A sixth track, **Classic AI to LLMs**, starts before learning. In [Search](docs/learn/maze.html) a robot finds its way through a maze of walls and mud. Four ways of searching race, and you can redraw the maze. In [Games](docs/learn/games.html) a drone chases the robot while it gathers batteries. The robot plans ahead, either for the drone's best reply or for a random one. In [Values](docs/learn/mdp.html) the floor is slippery and pits wait below a bridge. Every cell learns what it is worth, sweep by sweep, and the robot finds a safe plan. In [Q-learning](docs/learn/qlearn.html) the robot learns the bridge by trying. Then it learns four weights instead of a table. Each update is a step of gradient descent, the rule that trains a language model, and the weights work in a hall it has never seen. In [Tracking](docs/learn/track.html) a drone hides and the robot hears only a rough distance. Its guess closes in step by step, and a cloud of particles does nearly as well. In [From the robot to the LLM](docs/learn/ml.html) the robot learns which job a command asks for. Then the same model learns to guess the next word. That is the smallest language model, and the track hands over to the training lessons. You can grow the model with one button and watch RoPE turn. It counts every parameter of SmolLM2-360M by hand, and lets you design your own model.

| Every step | Scale |
|:-:|:-:|
| [![Each step: equation, the same equation with real numbers, and a heatmap of the tensor](docs/concepts/img/steps.webp)](docs/concepts/steps.html) | [![A log-scale ladder of model sizes from 153 thousand to 175 billion parameters](docs/concepts/img/scale.webp)](docs/concepts/scale.html) |
| **Agent Workshop** | **Field guide** |
| [![Eight coloured benches from collecting data to talking to the agent](docs/concepts/img/workshop.webp)](docs/concepts/workshop.html) | [![Specimen cards for attention, linear attention, Mamba and hybrids, and a recall race](docs/concepts/img/species.webp)](docs/concepts/species.html) |

Audit, research and the proposed architecture: [`design/phase0/`](design/phase0/).

## 🎨 Design

Colour is a map here, not decoration: every stage, track and teaching angle has its own hue, and no page sits on plain black or white. Numbers have their own colour system (cool for negative, warm for positive), so data never blends into the interface. Every text colour is tested against WCAG AA.

![The colour palettes: blueprint enamel, aurora, risograph light and dark, track colours and the riso angle inks](assets/palettes.svg)

The full system (worlds, type, motion, components, checks) is in [`design/DESIGN.md`](design/DESIGN.md); the symbols used across the course are in [`design/NOTATION.md`](design/NOTATION.md).

## 🛣️ What's next

The [roadmap](ROADMAP.md) lists what changed in each round and the next steps, each with a clear "done when".

## 📚 Credits

- Stuart Russell and Peter Norvig, *Artificial Intelligence: A Modern Approach*, 4th edition; Magnus Ekman, *Learning Deep Learning* (both Pearson; see [textbooks](textbooks/)); the CSU Dominguez Hills CSC 411/511 project *Adapting a Language Model for Agentic Tool Use*; Sebastian Raschka, [*Build a Large Language Model (From Scratch)*](https://github.com/rasbt/LLMs-from-scratch) and [*Components of a Coding Agent*](https://magazine.sebastianraschka.com/p/components-of-a-coding-agent).
- Andrej Karpathy, [nanoGPT](https://github.com/karpathy/nanoGPT); 3Blue1Brown, [*Neural networks*](https://www.3blue1brown.com/topics/neural-networks); Vaswani et al., [*Attention Is All You Need*](https://arxiv.org/abs/1706.03762).
- Weather data: [Open-Meteo](https://open-meteo.com) (CC BY 4.0). Text: Wikipedia (CC BY-SA 4.0). three.js and KaTeX (MIT), bundled for offline use.

<p align="center"><sub>MIT licence. Built to be taught from: fork it, change it, measure what you changed.</sub></p>
