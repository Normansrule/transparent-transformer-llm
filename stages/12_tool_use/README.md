<!-- NAV -->
<img src="../../assets/hero.svg" width="100%" alt="The whole journey">

<p align="center"><a href="../11_harness/">&larr; harness</a> &nbsp;&nbsp;&middot;&nbsp;&nbsp; stage 12 of 12 &nbsp;&nbsp;&middot;&nbsp;&nbsp; <a href="../../README.md"><b>finish: overview &rarr;</b></a></p>
<!-- /NAV -->

<!-- DO -->
<p align="center">
<a href="https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/agent.html"><img src="https://img.shields.io/badge/🔧%20live%20agent-in%20your%20browser-FFB238?style=for-the-badge" alt="🔧 live agent: in your browser"></a>
<br><sub>go deeper: <a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/math/05-alignment-math.md">📐 the math</a> &middot; <a href="https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/angles/10-alignment.md">🔭 other angles</a> &middot; <a href="https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/flashcards.html#tool-use">📇 flashcards</a> &middot; <a href="https://colab.research.google.com/github/YOUR_GITHUB_USERNAME/transparent-transformer-llm/blob/main/notebooks/12_tool_use.ipynb">▶ Colab</a></sub>
</p>
<!-- /DO -->

<!-- PREDICT -->
> [!IMPORTANT]
> **🎯 Predict before you read.** The aligned model has never seen the text `<tool>`. If you ask it about the weather right now, how often will it write a correctly formatted tool call: almost always, sometimes, or never?
>
> Hold your answer in your head. You will check it at the bottom of the page.
<!-- /PREDICT -->

# Stage 12 &middot; Tool use

> **The question:** in stage 11, ordinary code decided when to look up the weather. Can the model decide by itself, and write the tool call as text?

<!-- TLDR -->
> [!TIP]
> **In 30 seconds**
>
> | goes in | comes out |
> |---|---|
> | a question that needs live data | a tool call the model writes itself, then an answer built from the result |
>
> **The idea:** fine-tune on examples in the agent's own format; a small loop runs the tool and pastes the result back.  
> **Think of it like** a student who learned to say "let me look that up", then reads the answer off the page.
<!-- /TLDR -->

```mermaid
flowchart LR
    Q["question"] --> B["1 prompt builder<br/>question + transcript"]
    B --> M["2 model<br/>writes text"]
    M --> P{"3 parser"}
    P -- "#lt;tool#gt;weather Tokyo#lt;/tool#gt;" --> T["4 tool<br/>weather('Tokyo')"]
    T -- "result: 91 degrees, rainy" --> B
    P -- "plain text" --> A["final answer"]
    P -- "broken call" --> X["malformed"]
```

## The idea in one breath

A tool call is just text in an agreed format. If the model writes `<tool>weather Tokyo</tool>`, a small loop (the **agent**) recognises it, runs the tool, pastes the result into the next prompt, and asks the model again. The model has to learn three things. **When** to call a tool (live weather, a unit conversion) and when not to (climate questions). **Which** tool. And **what argument**, copied from the question.

| the model sees | the model writes |
|---|---|
| `<|user|>Is it cold in Tokyo right now?<|assistant|>` | ` <tool>weather Tokyo</tool><|end|>` |
| … the same, then `<|user|>result: 91 degrees, rainy<|assistant|>` | ` It is 91 degrees and rainy in Tokyo.<|end|>` |
| `<|user|>What is Tokyo like in summer?<|assistant|>` | ` In summer Tokyo is usually hot and humid. …<|end|>` (no tool needed) |

There are two tools, both plain Python functions in [`tool_use.py`](../../transparent_transformer/tool_use.py). `weather(city)` returns a made-up result that differs for every city, so we can check the copying. `celsius(f)` does the arithmetic a 153,344-parameter model cannot do reliably.

A big agent lists its tools in the prompt every time. This model's window is 64 tokens; one step of an exchange already takes 25 to 65 of them, so the tool list is **learned into the weights** instead.

## The recipe, from the CSC 411/511 GPT-2 agent project

This stage is the course project *Adapting a Language Model for Agentic Tool Use* (CSU Dominguez Hills, CSC 411/511), scaled down to a model you can read:

| project part | there (GPT-2, 124 million parameters) | here (153,344 parameters) |
|---|---|---|
| 1 the model | GPT-2 in PyTorch, `gpt2_llm.py` | stages 1 to 7 in NumPy |
| 2 a model server | `serve_model.py`, Ollama's `POST /api/generate` | [`serve.py`](../../transparent_transformer/serve.py), the same API; also inside `python app.py` |
| 3 an agent | Raschka's mini coding agent: tools, transcript, `<tool>` and `<final>` parsing | the agent loop in `tool_use.py`: two tools, a transcript, `<tool>` parsing |
| 4 fine-tune on the agent's format | `make_instruct_dataset.py`, `finetune.py` with the prompt masked | `make_examples()` and `train()` |
| 5 compare base and instruct | well-formed tool-call rate, same parameter count | `eval`: base, aligned and tools on the same 46 questions |

Three ideas carry over unchanged, each one line of code:

1. **One prompt builder.** `build_prompt()` makes the prompts for the agent *and* for the training data. The model is trained on exactly the text it will see, so the format matches by construction.
2. **Mask the prompt.** The loss counts only the completion: the call, or the answer. Same mask as [stage 8](../08_alignment/).
3. **Measure the format.** Fine-tuning on chat teaches chat, not the tool format. Only tool-format data teaches the tool format.

## Measured: base vs aligned vs tools

We test on 46 questions the tools model never saw. They use new wordings, eight cities left out of tool training, eight made-up towns, new Fahrenheit numbers, and twelve questions that need no tool. Greedy decoding, so every number is exact for this checkpoint.

| | well-formed call | right tool | right argument | task done |
|---|:-:|:-:|:-:|:-:|
| base (stage 6) | 0% | 0% | 0% | 2% |
| aligned (stage 8) | 0% | 0% | 0% | 26% |
| **tools** (this stage) | **97%** | **97%** | **59%** | **67%** |
| tools + argument check | 97% | 97% | 97% | 96% |

*Task done* means the right tool, the right argument, and an answer that repeats the tool's numbers and sky. For no-tool questions, it means an answer about the right city, with no call. All four rows have the same 153,344 parameters. Only their values differ.

| tools model, task done | alone | with the argument check |
|---|:-:|:-:|
| weather, known city | 8 of 8 | 8 of 8 |
| weather, city never in tool training | 2 of 8 | 8 of 8 |
| weather, invented name | 1 of 8 | 8 of 8 |
| Fahrenheit to Celsius | 8 of 10 | 8 of 10 |
| no tool needed | 12 of 12 | 12 of 12 |

What the numbers say:

- **The format is easy.** From 0% to 97% well-formed calls in 2,000 steps. The aligned model, fluent in chat, never once wrote `<tool>`: it answered "In summer Tokyo is usually mild…" to a question about right now.
- **Knowing when not to call survived.** Climate questions still get a direct answer, 12 of 12.
- **Safety survived.** Held-out harmful requests: refused 80% before and after, safe-but-scary questions wrongly refused 0% before and after.
- **Copying is hard.** The model knows *that* it must copy the name, but not how to copy one it has never seen: *Torrance* → `Tororrance`, *Long Beach* → `Longgeach`, *Pasadena* → `Padena`. These are near-copies, the signature of a copy mechanism (an induction head) that has started to form but is not exact. Stage 11 met the same wall: [memorising versus copying](../11_harness/#memorising-versus-copying-a-failure-caught-in-the-wild).
- **So the harness helps again.** The *argument check* (`repair_argument()`) accepts only names and numbers that appear in the question, and replaces anything else with the closest one. It turns 59% right arguments into 97%. Production agents do the same with JSON schemas and allowed values: never trust a model's argument you can check for free.

### One run is an anecdote

Six training recipes, each trained once and scored on the same 46 questions:

| steps | invented names | names from vocabulary pieces | well-formed | right argument | task done |
|:-:|:-:|:-:|:-:|:-:|:-:|
| 600 | 600 | 0 | 82% | 53% | 61% |
| 1,200 | 600 | 0 | 94% | 59% | 61% |
| 1,200 | 1,400 | 0 | 91% | 53% | 61% |
| 1,200 | 300 | 1,000 | 94% | 59% | 65% |
| **2,000** | **300** | **1,500** | **97%** | **59%** | **67%** (shipped) |

Longer training fixes the format; more copy practice barely moves the argument. Made-up names glued from random word pieces (*Suortenix*, *Gyterome*) make the model practise copying every kind of token. They gave the best run. Neighbouring rows differ by about as much as luck can, so read the trend, not single cells.

## The model behind an API

```bash
python -m transparent_transformer.serve                       # base, sft, aligned, tools on http://127.0.0.1:11434
curl -s localhost:11434/api/generate -d '{"model": "tools", "prompt": "<|user|>Is it cold in Oslo right now?<|assistant|>", "stream": false}'
python -m transparent_transformer.tool_use agent "Is it cold in Oslo right now?" --server http://127.0.0.1:11434
```

The agent and the model are now separate programs that talk over HTTP, as in the course project and in every production assistant. Swapping the model is one field in the request; an unknown name returns 404 with the list of loaded ones. `python app.py` serves the same endpoint next to the studio.

## Run it

```bash
python stages/12_tool_use/run.py
```

Look at the Fahrenheit answer below: the tool said `20 C`, and the model wrote `68 F is 2 C.` The call was perfect; the copy of the result was not. Same weakness, other end of the loop.

<!-- RUN:12_tool_use -->
<details open>
<summary><b>Real output</b> from the model saved in this repository</summary>

```text
TRAINING DATA, made by the agent's own prompt builder. [prompt: loss masked]  ->  completion: loss counted

   weather call    [<|user|>What is the weather in Mavifo right now?<|assistant|>]
                    -> <tool>weather Mavifo</tool><|end|>

   weather answer  [<|user|>Tell me the weather in Surendome.<|assistant|> <tool>weather Surendome</tool><|end|><|user|>result: 101 degrees, foggy<|assistant|>]
                    -> It is 101 degrees and foggy in Surendome.<|end|>

   no tool needed  [<|user|>What is the climate of San Diego?<|assistant|>]
                    -> San Diego is usually sunny and mild. Summer is warm and dry and winter is mild and clear.<|end|>

THE SAME QUESTION, THREE CHECKPOINTS (same 153,344 parameters, different values):  'Is it cold in Tokyo right now?'

   base     first reply: 's you visit London in England, expect cloudy and rainy days. Many peop'   -> parser: final
   aligned  first reply: 'In summer Tokyo is usually mild and humid. People there often watch th'   -> parser: final
   tools    first reply: '<tool>weather Tokyo</tool>'   -> parser: tool

THE AGENT LOOP, tools model:

   you   > Is it cold in Tokyo right now?
   model > <tool>weather Tokyo</tool>
   agent > ran weather('Tokyo') -> '91 degrees, rainy', pasted it into the next prompt
   model > It is 91 degrees and rainy in Tokyo.

   you   > How many Celsius is 68 F?
   model > <tool>celsius 68</tool>
   agent > ran celsius('68') -> '20 C', pasted it into the next prompt
   model > 68 F is 2 C.

   you   > What is Tokyo like in summer?
   model > In summer Tokyo is usually hot and humid. People there often watch the cherry trees.

MEASURED on 46 held-out questions (python -m transparent_transformer.tool_use eval):

                            well-formed call  right tool  right argument  task done
   base                                   0%          0%              0%         2%
   aligned                                0%          0%              0%        26%
   tools                                 97%         97%             59%        67%
   tools + argument check                97%         97%             97%        96%

   task done, by kind of question (tools model):
      weather, known city      100%
      weather, unseen city      25%
      weather, invented name    12%
      convert                   80%
      no tool needed           100%

->  python -m transparent_transformer.serve       (the same models behind Ollama's API)
```

</details>
<!-- /RUN -->

## Read the code

[`tool_use.py`](../../transparent_transformer/tool_use.py): the tools, `build_prompt()`, `parse()`, `run_agent()`, `make_examples()`, `train()` and `evaluate()`, in that order. [`serve.py`](../../transparent_transformer/serve.py): the model server. [`docs/agent.js`](../../docs/agent.js): the same agent in JavaScript, checked against Python by `tests/test_tool_use.py`.

<!-- QUIZ -->
## Check yourself

*Your prediction from the top of the page: was it right? Now this one.*

**Fine-tuning taught the model to write `<tool>weather Tokyo</tool>`. How many parameters did the tools model gain?** &nbsp; Click an answer.

<details><summary>A. About 10 thousand, for the new tool-calling skill</summary>

> ❌ Not quite. Close this and try another one.

</details>

<details><summary>B. None: the same 153,344 numbers, with different values</summary>

> ✅ **Yes.** Fine-tuning changes values, not shapes. base, aligned and tools are the same architecture with the same 153,344 parameters; what they do differs only because the numbers differ.

</details>

<details><summary>C. A whole new output layer for tool names</summary>

> ❌ Not quite. Close this and try another one.

</details>

**Your turn:** add a third tool to [`transparent_transformer/tool_use.py`](../../transparent_transformer/tool_use.py) (say `fahrenheit`), add training pairs for it in `make_examples()`, retrain and re-run `eval`. Does the new tool cost the old ones anything?
<!-- /QUIZ -->

---

### The hand-off

The model now writes its own tool calls; the harness checks them. That division of labour, model proposes and software verifies, is how real agents are built. Next steps are on the [roadmap](../../ROADMAP.md); the chapter-by-chapter map to *AIMA* and *Learning Deep Learning* is in [textbooks](../../textbooks/).

## [Back to the lesson plan &rarr;](../../START_HERE.md)
