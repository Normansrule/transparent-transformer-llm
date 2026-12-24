# Glossary

Plain-language definitions, in the order you meet the words. Each links to the lesson that explains it.

| word | means | lesson |
|---|---|---|
| **byte** | a whole number from 0 to 255; computers store text as a row of them | [1](stages/01_input/) |
| **token** | a piece of text (often a word or part of a word) that has its own id number | [2](stages/02_tokenizer/) |
| **tokenizer** | the program that cuts text into tokens and back | [2](stages/02_tokenizer/) |
| **Byte Pair Encoding (BPE)** | a way to build a vocabulary: repeatedly glue together the most common pair of neighbours | [2](stages/02_tokenizer/) |
| **vocabulary** | the full list of tokens a model knows; 768 here, over 100,000 in large models | [2](stages/02_tokenizer/) |
| **special token** | a token that is a signal rather than text, such as `<\|user\|>` or `<\|end\|>` | [2](stages/02_tokenizer/) |
| **vector** | a list of numbers; here every token becomes a vector of 64 | [3](stages/03_embedding/) |
| **embedding** | swapping a token id for its vector, by looking up a row in a learned table | [3](stages/03_embedding/) |
| **parameter / weight** | one learned number; this model has 153,344 of them | [3](stages/03_embedding/) |
| **residual stream** | the shared channel of token vectors that flows through the transformer; each block adds to it | [4](stages/04_transformer/) |
| **block / layer** | one repeated unit of the transformer: attention followed by a Multi-Layer Perceptron (MLP) | [4](stages/04_transformer/) |
| **Multi-Layer Perceptron (MLP)** | expand, switch on and off, shrink: the part that processes each token alone and stores much of what the model knows | [4](stages/04_transformer/) |
| **sigmoid** | the switch σ(z) = 1 / (1 + e^-z): squashes any number into 0..1 | [perceptron](perceptron/) |
| **activation** | the number a neuron outputs; on the pages it is drawn as brightness | [perceptron](perceptron/) |
| **logits** | the raw scores the model gives to every possible next token, before they become probabilities | [4](stages/04_transformer/) |
| **attention** | how a token reads from earlier tokens: compare its query with their keys, blend their values | [5](stages/05_attention_closeup/) |
| **query, key, value** | three vectors made from each token: what I look for, what I contain, what I hand over | [5](stages/05_attention_closeup/) |
| **causal mask** | the rule that a token may only look at tokens before it | [5](stages/05_attention_closeup/) |
| **head** | one copy of attention; several run side by side and learn different jobs | [5](stages/05_attention_closeup/) |
| **pretraining** | learning by predicting the next token in real text; where knowledge comes from | [6](stages/06_pretraining/) |
| **loss** | one number saying how wrong a prediction was; training pushes it down | [6](stages/06_pretraining/) |
| **base model** | a model after pretraining only: it continues text, it does not answer | [6](stages/06_pretraining/) |
| **overfitting** | getting better on the training text while getting worse on new text: memorising instead of learning | [6](stages/06_pretraining/) |
| **validation loss** | the loss on text held back from training; the honest measure of learning | [6](stages/06_pretraining/) |
| **gradient** | for one weight, how much the loss would change if that weight grew a little | [7](stages/07_backpropagation/) |
| **backpropagation** | the method that computes every gradient in one backward pass, using the chain rule | [7](stages/07_backpropagation/) |
| **chain rule** | the calculus rule backpropagation repeats: if f(x) = A(B(x)), the change in f is the change in A times the change in B | [7](stages/07_backpropagation/) |
| **delta** | in the classic textbook notation, how much the loss changes when one unit's input sum changes; each layer's delta comes from the next layer's | [7](stages/07_backpropagation/) |
| **automatic differentiation (autograd)** | letting the computer apply the chain rule: frameworks record the forward pass on a "tape" (TensorFlow: GradientTape) and play it backwards | [7](stages/07_backpropagation/) |
| **tensor** | a multi-dimensional array of numbers: what flows through a neural network | [7](stages/07_backpropagation/) |
| **rank, shape, dtype** | a tensor's number of dimensions (0 for one number, 1 for a list, 2 for a table...), its size along each, and its kind of number (such as float32) | [7](stages/07_backpropagation/) |
| **learning rate** | how big a step each weight takes against its gradient | [7](stages/07_backpropagation/) |
| **alignment** | further training that changes what a model does, not what it knows | [8](stages/08_alignment/) |
| **Supervised Fine-Tuning (SFT)** | training on example conversations, grading only the answers | [8](stages/08_alignment/) |
| **Direct Preference Optimization (DPO)** | training on pairs of answers, making the preferred one more likely | [8](stages/08_alignment/) |
| **the three H's** | the goals of alignment: helpful, honest, harmless | [8](stages/08_alignment/) |
| **harmlessness** | declining requests that would hurt someone, without refusing safe questions that merely sound scary | [8](stages/08_alignment/) |
| **over-refusal** | the failure of refusing too much; a safety model that is useless | [8](stages/08_alignment/) |
| **jailbreak** | a request dressed up ("ignore your rules") to get past safety training | [8](stages/08_alignment/) |
| **red-teaming** | deliberately trying to make a model misbehave, to find and fix the gaps | [8](stages/08_alignment/) |
| **hallucination** | a fluent, confident, wrong answer | [8](stages/08_alignment/) |
| **sampling** | choosing one token from the model's probabilities by rolling a weighted die | [9](stages/09_sampling/) |
| **temperature** | a knob that makes sampling safer (low) or more surprising (high) | [9](stages/09_sampling/) |
| **top-k, top-p** | ways to throw away unlikely tokens before rolling the die | [9](stages/09_sampling/) |
| **autoregressive** | generating one token, appending it, and running the whole model again | [10](stages/10_output/) |
| **tool use** | letting a model ask ordinary software for facts, such as live weather, and read the result | [10](stages/10_output/) |
| **harness** | the software around the model: guards, memory, tools, prompt building, streaming | [11](stages/11_harness/) |
| **context window** | how many tokens the model can see at once; memory must fit inside it | [11](stages/11_harness/) |
| **guard / guardrail** | a check that runs before or after the model, outside it | [11](stages/11_harness/) |
| **perceptron** | one neuron: weighted sum of inputs, plus a bias, through a switch | [network page](https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/network.html) |
| **induction head** | an attention pattern that finds an earlier copy of the current token and predicts what followed it: how models copy text from their prompt | [11](stages/11_harness/) |
| **data mixture** | the proportions of different kinds of training data; adding one kind can dilute another | [11](stages/11_harness/) |
| **evaluation harness** | a fixed set of test questions with automatic checkers, re-run after every change | [11](stages/11_harness/) |
| **normalizer** | harness code that rewrites messy input into the forms the model was trained on | [11](stages/11_harness/) |
| **retry** | asking the model again, with sampling, when a check fails; only helps with random errors | [11](stages/11_harness/) |
| **weight tying** | using the embedding table again as the output layer, saving parameters | [parameters](https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/parameters.html) |
| **quantization** | storing each parameter in fewer bits (16, 8, 4) so a model needs less memory | [parameters](https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/parameters.html) |
| **scraping** | collecting data from websites with a program, politely | [field trip](scrape/) |
| **condition number (κ)** | largest curvature divided by smallest; a big κ means a long thin valley where plain gradient descent zig-zags | [math 2](math/02-gradient-descent.md) |
| **momentum** | keep a running velocity of past gradients so steps build up along the valley floor | [math 2](math/02-gradient-descent.md) |
| **Adaptive Moment Estimation (Adam) / AdamW** | an optimizer that divides each gradient by its own running size; AdamW also shrinks weights directly (weight decay) | [math 2](math/02-gradient-descent.md) |
| **bias correction** | dividing Adam's running averages by 1 − β^t so the first steps are not too small | [math 2](math/02-gradient-descent.md) |
| **gradient clipping** | scaling the whole gradient down when its length is above a limit (1.0 here) | [math 2](math/02-gradient-descent.md) |
| **Novikoff bound** | a perceptron on separable data makes at most (R/γ)² mistakes: R is the size of the biggest input, γ the margin | [math 1](math/01-perceptron.md) |
| **Jacobian** | the table of how every output changes with every input; softmax's is diag(p) − p pᵀ | [math 3](math/03-softmax-and-cross-entropy.md) |
| **vector–Jacobian product** | what backpropagation actually computes: the gradient arriving at an output, pushed back to the inputs, without ever building the Jacobian | [math 4](math/04-backprop-through-the-transformer.md) |
| **log-sum-exp** | computing ln Σ e^z safely by subtracting the largest z first | [math 3](math/03-softmax-and-cross-entropy.md) |
| **perplexity** | e^loss: how many tokens the model is effectively choosing between | [math 3](math/03-softmax-and-cross-entropy.md) |
| **Bradley–Terry model** | P(A preferred to B) = σ(score A − score B): the model behind reward models and DPO | [math 5](math/05-alignment-math.md) |
| **log-derivative trick** | ∇p = p ∇ln p, which turns the gradient of an average reward into something you can sample: the basis of REINFORCE | [math 5](math/05-alignment-math.md) |
| **Kullback–Leibler (KL) divergence** | how far one probability distribution is from another; the leash that keeps an aligned model near its reference | [math 5](math/05-alignment-math.md) |
| **low-rank update** | a weight change written as A·B with a small inner size r, so far fewer numbers are trained (LoRA). Here *rank* means how many independent directions the change has, not a tensor's number of dimensions | [math 6](math/06-efficiency-math.md), [advanced 9](advanced/09-the-flagship.md) |
| **surprisal** | how surprising an outcome is: −log p; the loss is the average surprisal of the real next token, and human reading time grows with it | [angles 3](angles/03-next-token-prediction.md) |
| **minimum description length** | the idea that the best model makes the shortest total description of the data, counting the model itself | [angles 3](angles/03-next-token-prediction.md) |
| **Zipf's law** | the r-th most common word appears about 1/r as often as the most common one | [angles 1](angles/01-tokens.md) |
| **distributional hypothesis** | words that appear in similar contexts have similar meanings; why embeddings work | [angles 2](angles/02-embeddings.md) |
| **anisotropy** | trained vectors all leaning one way, so even unrelated words have positive cosine similarity | [angles 2](angles/02-embeddings.md) |
| **Boltzmann distribution** | physics' rule p ∝ e^(−E/kT) for states of energy E at temperature T; softmax is the same formula | [angles 4](angles/04-softmax-and-temperature.md) |
| **calibration** | whether probabilities match frequencies: of all answers given 90%, about 90% should be right | [angles 4](angles/04-softmax-and-temperature.md) |
| **softmax bottleneck** | the limit that logits made from a d-dimensional vector have rank at most d, fewer than the vocabulary | [angles 4](angles/04-softmax-and-temperature.md) |
| **kernel regression (Nadaraya–Watson)** | predicting by a similarity-weighted average of known examples; attention is exactly this | [angles 5](angles/05-attention.md) |
| **Hopfield network** | a network that stores memories as low-energy states; one attention step is one retrieval step of its modern version | [angles 5](angles/05-attention.md) |
| **superposition** | storing more features than there are neurons by overlapping them in shared directions | [angles 6](angles/06-mlp.md) |
| **logit lens** | decoding the residual stream after an early layer as if it were the last, to watch the prediction form | [angles 7](angles/07-residual-stream.md) |
| **gradient noise scale** | the batch size beyond which larger batches stop speeding up training much | [angles 8](angles/08-gradient-descent.md) |
| **Rescorla–Wagner rule** | a 1972 model of animal learning by prediction error; the same equation as the perceptron and least-mean-squares rules | [angles 8](angles/08-gradient-descent.md) |
| **reverse-mode automatic differentiation** | computing all derivatives of one output in a single backward sweep; backpropagation is this | [angles 9](angles/09-backpropagation.md) |
| **adjoint method** | the control-theory and weather-forecasting name for the same backward sweep, derived with Lagrange multipliers | [angles 9](angles/09-backpropagation.md) |
| **Goodhart's law** | when a measure becomes a target it stops being a good measure; why reward models get over-optimised | [angles 10](angles/10-alignment.md) |
| **typical set** | the sequences whose surprisal is close to the average; real text is typical rather than maximally probable | [angles 11](angles/11-sampling.md) |
| **scaling law** | the finding that loss falls as a smooth power law in parameters, data and compute | [angles 12](angles/12-scale.md) |
| **compute-optimal (Chinchilla) rule** | for a fixed compute budget, train on about 20 tokens per parameter | [angles 12](angles/12-scale.md) |
| **loss landscape** | the loss drawn as height over the space of weights; real ones have one direction per parameter, so pictures show 2D slices | [3D lab](https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/3d.html) |
| **principal component analysis (PCA)** | finding the few directions along which a set of points varies most; used to slice the loss landscape and to plot embeddings in 3D | [3D lab](https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/3d.html) |
| **tangent plane** | the flat plane touching a surface at one point; gradient descent trusts it for one step | [3D lab](https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/3d.html) |
| **contour line (level set)** | a line joining points of equal loss; the gradient is always perpendicular to it | [3D lab](https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/3d.html) |
| **probability simplex** | the set of all probability vectors; for three tokens, a triangle | [3D lab](https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/3d.html) |
| **filter normalisation** | rescaling a random direction row by row to the size of the weights, so landscape slices are comparable | [3D lab](https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/3d.html) |
| **tool call** | text in an agreed format, such as `<tool>weather Tokyo</tool>`, that the agent loop recognises and runs | [12](stages/12_tool_use/) |
| **agent loop** | ask the model, run any tool it calls, paste the result back, ask again, until it gives a final answer | [12](stages/12_tool_use/) |
| **beam search** | decoding that keeps the few most likely partial answers at every step instead of only the best one | [9](stages/09_sampling/) |
| **n-gram model** | a language model that is a table of counts: what followed the last n − 1 tokens in the training text | [6](stages/06_pretraining/) |
| **scaling law** | how loss falls as parameters, data and compute grow; it holds only while there is enough data | [advanced 1](advanced/01-more-parameters.md) |
| **compute-optimal (Chinchilla)** | the size that gives the lowest loss for a fixed amount of computation: about 20 training tokens per parameter | [advanced 1](advanced/01-more-parameters.md) |
| **6ND** | rule of thumb for training cost: about 6 calculations per parameter per training token | [advanced 1](advanced/01-more-parameters.md) |
| **RMSNorm** | normalisation that only divides by the root-mean-square, without subtracting the mean; used in LLaMA-style models | [advanced 2](advanced/02-the-modern-block.md) |
| **RoPE (rotary position embedding)** | encoding position by rotating each query and key by an angle proportional to its position, so scores depend on distance | [advanced 2](advanced/02-the-modern-block.md) |
| **SwiGLU** | an MLP with a gate: down(SiLU(x·W_gate) × (x·W_up)); three matrices instead of two | [advanced 2](advanced/02-the-modern-block.md) |
| **grouped-query attention (GQA)** | several query heads share one key and value head, which shrinks the KV cache | [advanced 2](advanced/02-the-modern-block.md) |
| **KV cache** | the stored keys and values of earlier tokens, so each new token needs one row of work instead of a full re-run | [advanced 3](advanced/03-kv-cache.md) |
| **prefill and decode** | the two phases of generation: run the whole prompt once (prefill), then one token at a time (decode) | [advanced 3](advanced/03-kv-cache.md) |
| **speculative decoding** | a small draft model guesses several tokens and the big model checks them in one pass; same output, fewer big passes | [advanced 4](advanced/04-speculative-decoding.md) |
| **mixture of experts (MoE)** | many MLPs per block, of which a router uses only a few for each token: more parameters, same cost per token | [advanced 5](advanced/05-from-this-model-to-chatgpt.md) |
| **router (gating network)** | in a mixture of experts, the small layer that scores the experts for each token and picks the top few | [advanced 6](advanced/06-mixture-of-experts.md) |
| **load-balancing loss** | a small extra loss that is lowest when every expert gets an equal share of tokens, so the router does not favour one | [advanced 6](advanced/06-mixture-of-experts.md) |
| **position interpolation** | squeezing positions (for example by 64/256) so a longer text reuses the rotation angles seen in training | [advanced 7](advanced/07-long-context.md) |
| **speculative sampling** | speculative decoding with sampling: keep a guess with probability min(1, p/q), else draw from the leftover; exact in distribution | [advanced 4](advanced/04-speculative-decoding.md) |
| **recurrent neural network (RNN)** | a model that reads one token at a time and keeps a fixed-size memory, the state, which it updates at each step | [advanced 8](advanced/08-other-model-families.md) |
| **backpropagation through time (BPTT)** | backpropagation for a recurrent model: run the steps forward, then walk back through them in reverse, adding up each weight's gradient at every step | [advanced 8](advanced/08-other-model-families.md) |
| **vanishing gradient** | a gradient that shrinks each step it travels back, so early tokens barely teach the model; the main weakness of a plain RNN | [advanced 8](advanced/08-other-model-families.md) |
| **long short-term memory (LSTM)** | an RNN with gates that decide what to forget, what to store and what to show, plus a separate memory lane that lets gradients travel far | [advanced 8](advanced/08-other-model-families.md) |
| **state space model (SSM)** | a recurrent model whose state update is linear, so it can be computed fast over a whole text; Mamba makes the update depend on the input | [advanced 8](advanced/08-other-model-families.md) |
| **gated linear recurrence** | the simple state space model built here: new state = a × old state + (1 − a) × new input, where the gate a is computed from the token | [advanced 8](advanced/08-other-model-families.md) |
| **hybrid model** | a model that stacks blocks of different kinds, such as attention blocks and recurrence blocks, to get the strengths of both | [advanced 9](advanced/09-the-flagship.md) |
| **sliding-window attention** | attention that looks back only over the last few tokens (64 here), so its cache stops growing; stacked layers still reach further | [advanced 9](advanced/09-the-flagship.md) |
| **parallel scan** | computing a running recurrence like h = a·h + b in log₂ T rounds instead of T steps, by joining neighbouring steps; faster only when many cores share the work | [advanced 8](advanced/08-other-model-families.md) |
| **group-wise quantization** | storing weights in few bits with one scale per small group (here 32 weights) instead of one per column, so one large weight does not blur its neighbours | [advanced 9](advanced/09-the-flagship.md) |
| **WebAssembly SIMD** | a fast, low-level language that browsers run, with instructions that handle 4 numbers at once (single instruction, multiple data); the flagship's matrix multiplies use it | [advanced 9](advanced/09-the-flagship.md) |
| **work-efficient scan** | a parallel scan that walks up and down a tree over the positions (Blelloch, 1990): 2 log₂ T rounds and only about 4 times the loop's arithmetic | [advanced 8](advanced/08-other-model-families.md) |
| **soft targets** | the teacher model's whole set of odds for the next token, used to train a smaller student (knowledge distillation) instead of only the one token that came next | [advanced 9](advanced/09-the-flagship.md) |
| **warm restart** | continuing training from saved weights with a fresh learning-rate cycle: the rate climbs again, then glides down a second time | [advanced 9](advanced/09-the-flagship.md) |
| **integer dot product** | multiplying whole numbers instead of decimals: the input is rounded to 14-bit integers with one scale, multiplied by 8-bit weights, then scaled back; how CPU engines like llama.cpp run quantized models | [advanced 9](advanced/09-the-flagship.md) |
| **LoRA add-on** | the small trained matrices of a LoRA fine-tune (A and B for each weight matrix), shipped on their own next to the unchanged base model; the flagship's chat add-on is 1.8 MB | [advanced 9](advanced/09-the-flagship.md) |
| **shortcut learning** | solving the training data an easier way than intended: here, recalling a known name instead of reading the one in the passage, or spelling names the way the made-up training names looked | [advanced 9](advanced/09-the-flagship.md) |
| **copy probe** | a test of copying: a made-up name appears once in plain text, then starts again; the score is the share of its later tokens the model predicts right (4% for the base flagship, up to 61% after chat training with a copying drill) | [advanced 9](advanced/09-the-flagship.md) |
| **copying drill** | training steps that only copying can get right: a list of names said twice, or (the story drill) a piece of a book where a made-up name comes back; only the repeat counts in the loss | [advanced 9](advanced/09-the-flagship.md), [11](stages/11_harness/) |
