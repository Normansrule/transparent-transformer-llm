# 📚 Textbooks: where each chapter lives in this repository

Two textbooks, chapter by chapter, mapped to the lesson, code or lab that builds the same idea on a model you can open. Read a chapter, then run its row.

- **AIMA**: Stuart Russell and Peter Norvig, *Artificial Intelligence: A Modern Approach*, 4th edition (Pearson, 2020).
- **LDL**: Magnus Ekman, *Learning Deep Learning: Theory and Practice of Neural Networks, Computer Vision, Natural Language Processing, and Transformers Using TensorFlow* (Addison-Wesley / Pearson, 2021).

✅ covered &nbsp; ➕ added for this map (round v26) &nbsp; ◻ gap, on the [roadmap](../ROADMAP.md) &nbsp; · out of scope (no language model in it)

> [!NOTE]
> Chapter numbers are from the editions above; check them against your printing. The text in this repository is written fresh; it follows the books' order of ideas, not their wording.

## The shortest path through both books

| read | then run | what you see |
|---|---|---|
| LDL 1, AIMA 19 | [perceptron](../perceptron/README.md), [math 1](../math/01-perceptron.md) | one neuron learns a line |
| LDL 2–3, AIMA 21 | [stage 7](../stages/07_backpropagation/README.md), [3D lab](../docs/3d.html) | gradient descent on a real loss surface |
| LDL 4, AIMA 20 | [math 3](../math/03-softmax-and-cross-entropy.md), [stage 10](../stages/10_output/README.md) | softmax and cross-entropy are maximum likelihood |
| AIMA 23 | [stage 6: a baseline from 1948](../stages/06_pretraining/README.md#a-baseline-from-1948-counting-instead-of-learning) ➕ | counting beats guessing; attention beats counting |
| LDL 12–13, AIMA 24 | [stage 3](../stages/03_embedding/README.md), [inside](../docs/inside.html) | embeddings: nearby vectors, related tokens |
| LDL 15, AIMA 24 | [stages 4–5](../stages/04_transformer/README.md) | attention, measured on one sentence |
| LDL 11, AIMA 4 | [stage 9, beam search](../stages/09_sampling/README.md#beam-search-keep-several-answers-alive) ➕ | greedy vs beam vs sampling, with log-probabilities |
| AIMA 2, 22 | [stage 11](../stages/11_harness/README.md), [stage 12](../stages/12_tool_use/README.md) ➕ | an agent loop around the model; the model learns to call tools |
| AIMA 27 | [stage 8](../stages/08_alignment/README.md), [minds and machines](../understand/5-minds-and-machines.md) | alignment, measured; the debate about minds |

## AIMA, 4th edition

| chapter | in this repository | |
|---|---|:-:|
| 1 Introduction | [understand 1: what is AI](../understand/1-what-is-ai.md) (the four approaches; this repo builds a rational agent), [history](../understand/4-history.md) | ✅ |
| 2 Intelligent Agents | [understand 2: agents](../understand/2-agents.md) (PEAS, environment types, five agent programs), [stage 11 harness](../stages/11_harness/README.md) | ✅ |
| 3 Solving Problems by Searching | [stage 9](../stages/09_sampling/README.md): decoding is search over token sequences; beam search keeps a bounded frontier (best-first with a size limit) | ➕ |
| 4 Search in Complex Environments | gradient descent is hill climbing in a continuous space ([3D lab](../docs/3d.html), [math 2](../math/02-gradient-descent.md)); local beam search → `beam_search()` in `sampling.py` | ➕ |
| 5 Adversarial Search and Games | | · |
| 6 Constraint Satisfaction Problems | | · |
| 7–10 Logic and Knowledge Representation | [understand 2](../understand/2-agents.md#how-states-are-represented) (atomic, factored, structured vs distributed representations); [interpretability](../interpretability/README.md) (where facts are stored) | ✅ |
| 11 Automated Planning | [stage 12](../stages/12_tool_use/README.md): the agent loop acts, observes the result and acts again; a two-tool plan is on the roadmap | ◻ |
| 12 Quantifying Uncertainty | [stage 9](../stages/09_sampling/README.md) and [stage 10](../stages/10_output/README.md): the model's output is a probability distribution; temperature reshapes it | ✅ |
| 13 Probabilistic Reasoning (Bayesian networks) | | · |
| 14 Probabilistic Reasoning over Time | [stage 4](../stages/04_transformer/README.md) (a transformer conditions on the whole window instead of a hidden state); a recurrent baseline is on the roadmap | ◻ |
| 15 Probabilistic Programming | | · |
| 16 Making Simple Decisions (utility) | [reward model](../transparent_transformer/reward_model.py): a learned utility over answers | ✅ |
| 17 Making Complex Decisions (MDPs) | [RLHF](../transparent_transformer/rlhf.py): generating an answer as a sequence of decisions scored at the end | ✅ |
| 18 Multiagent Decision Making | | · |
| 19 Learning from Examples | [stage 6](../stages/06_pretraining/README.md) (training vs validation loss), [train your own](../docs/train.html) (the overfitting experiment, model selection by validation loss); model size against data, with early stopping ([advanced 1](../advanced/01-more-parameters.md)) | ✅ |
| 20 Learning Probabilistic Models | maximum likelihood = minimum cross-entropy ([math 3](../math/03-softmax-and-cross-entropy.md)); the n-gram model is maximum likelihood by counting | ➕ |
| 21 Deep Learning | stages [4](../stages/04_transformer/README.md) and [7](../stages/07_backpropagation/README.md): computation graphs, backpropagation by hand, AdamW, layer normalisation, residual connections; [math 4](../math/04-backprop-through-the-transformer.md) | ✅ |
| 22 Reinforcement Learning | [RLHF](../transparent_transformer/rlhf.py) and [self-improvement](../transparent_transformer/self_improve.py), in [stage 8](../stages/08_alignment/README.md) | ✅ |
| 23 Natural Language Processing | [stage 2](../stages/02_tokenizer/README.md) (tokenisation, byte-pair encoding); the n-gram language model with interpolation smoothing, scored against the transformer on the same text ([stage 6](../stages/06_pretraining/README.md#a-baseline-from-1948-counting-instead-of-learning)) | ➕ |
| 24 Deep Learning for NLP | embeddings ([stage 3](../stages/03_embedding/README.md)), the transformer ([4](../stages/04_transformer/README.md)–[5](../stages/05_attention_closeup/README.md)), pretraining and fine-tuning ([6](../stages/06_pretraining/README.md), [8](../stages/08_alignment/README.md), [12](../stages/12_tool_use/README.md)), decoding with beam search ([9](../stages/09_sampling/README.md)); the modern block and fast decoding ([advanced 2–4](../advanced/)) | ✅ ➕ |
| 25 Computer Vision | | · |
| 26 Robotics | | · |
| 27 Philosophy, Ethics, and Safety of AI | [stage 8](../stages/08_alignment/README.md) (honesty and refusals, measured), [understand 5: minds and machines](../understand/5-minds-and-machines.md) (including the Orch OR debate) | ✅ |
| 28 The Future of AI | [understand 7: beyond the transformer](../understand/7-beyond-the-transformer.md), [8: Claude and ChatGPT](../understand/8-claude-and-chatgpt.md) | ✅ |

## Learning Deep Learning (Ekman)

| chapter | in this repository | |
|---|---|:-:|
| 1 The Rosenblatt Perceptron | [perceptron](../perceptron/README.md), [perceptron lab](../docs/perceptron.html), [math 1](../math/01-perceptron.md) | ✅ |
| 2 Gradient-Based Learning | [math 2](../math/02-gradient-descent.md), [3D lab](../docs/3d.html) (the real loss landscape), [angles: gradient descent](../angles/08-gradient-descent.md) | ✅ |
| 3 Sigmoid Neurons and Backpropagation | [stage 7](../stages/07_backpropagation/README.md); every gradient checked numerically in `tests/test_gradients.py` | ✅ |
| 4 Multiclass Classification | next-token prediction is 768-way classification: softmax and cross-entropy in [stage 10](../stages/10_output/README.md) and [math 3](../math/03-softmax-and-cross-entropy.md) | ✅ |
| 5 Toward DL: Frameworks and Network Tweaks | AdamW, warmup and cosine decay, gradient clipping, layer norm, residuals in `optimizer.py` and `layers.py`, tried live on the [train page](../docs/train.html); RMSNorm and gated MLPs ([advanced 2](../advanced/02-the-modern-block.md)) | ✅ |
| 6 Fully Connected Networks for Regression | the MLP inside each block ([angles: MLP](../angles/06-mlp.md)); regression itself is not used | · |
| 7–8 Convolutional Networks, Pretrained Models | pretrained-then-fine-tuned is stages 6 → 8 → 12; convolution itself is out of scope | · |
| 9 Recurrent Neural Networks | a recurrent baseline on the same corpus is on the roadmap | ◻ |
| 10 Long Short-Term Memory | same roadmap item | ◻ |
| 11 Text Autocompletion with LSTM and Beam Search | autocompletion is what the base model does ([stage 6](../stages/06_pretraining/README.md)); beam search in [stage 9](../stages/09_sampling/README.md#beam-search-keep-several-answers-alive) | ➕ |
| 12 Neural Language Models and Word Embeddings | [stage 3](../stages/03_embedding/README.md), nearest tokens on the [inside page](../docs/inside.html) | ✅ |
| 13 word2vec and GloVe | [angles: embeddings](../angles/02-embeddings.md) (the distributional idea and its references) | ✅ |
| 14 Sequence-to-Sequence Networks | [stage 4: three shapes of transformer](../stages/04_transformer/README.md#three-shapes-of-transformer) (encoder–decoder, encoder only, decoder only) | ➕ |
| 15 Attention and the Transformer | stages [4](../stages/04_transformer/README.md) and [5](../stages/05_attention_closeup/README.md), [angles: attention](../angles/05-attention.md) | ✅ |
| 16 Image Captioning | | · |
| 17 Medley of Additional Topics | [efficiency](../efficiency/README.md) (LoRA, quantization), [interpretability](../interpretability/README.md) | ✅ |
| 18 Summary and Next Steps | [understand](../understand/README.md), this map, the [roadmap](../ROADMAP.md) | ✅ |
| Appendix D: GPT, BERT, RoBERTa | this model is a GPT (decoder-only, next-token objective): [stage 4](../stages/04_transformer/README.md), [stage 6](../stages/06_pretraining/README.md); from GPT-2 to LLaMA and ChatGPT ([advanced 2](../advanced/02-the-modern-block.md), [5](../advanced/05-from-this-model-to-chatgpt.md)) | ✅ |
| Appendix H: Gated Recurrent Units | with the recurrent baseline | ◻ |

## What was built for this map (round v26)

| idea | book | code | measured |
|---|---|---|---|
| n-gram language model with interpolation smoothing | AIMA 23, 20 | [`ngram.py`](../transparent_transformer/ngram.py) | 5-gram loss 0.59 vs the transformer's 0.35 on the same validation text |
| beam search decoding | LDL 11, AIMA 3–4, 24 | `beam_search()` in [`sampling.py`](../transparent_transformer/sampling.py) | see [stage 9](../stages/09_sampling/README.md#beam-search-keep-several-answers-alive) |
| an agent that writes its own tool calls | AIMA 2, 22; the CSC 411/511 GPT-2 agent project | [`tool_use.py`](../transparent_transformer/tool_use.py), [`serve.py`](../transparent_transformer/serve.py) | see [stage 12](../stages/12_tool_use/README.md) |
