# Transparent Transformer: The See-Through AI & ML Academy
Project context for Claude. Read fully before every task.

## Mission
Transparent Transformer makes Artificial Intelligence (AI), Machine Learning (ML) and Large Language Models (LLMs) understandable to anyone, by showing every number, every equation and every step instead of hiding them. It grows the existing repo Normansrule/transparent-transformer-llm (Python package `transparent_transformer`) into a full learning platform: a self-paced, classroom-style course that ships as a web app and a downloadable desktop app from one codebase. Nothing is a black box.

## Teaching principles
1. Every concept is taught from five angles: intuition (a plain-language analogy), visual (an animated or 3D diagram), math (the full equations, derived step by step), a worked numeric example (real numbers you can follow by hand), and code (short, runnable, commented). Each comes with references.
2. Show the real thing: real tensors, shapes, weights and gradients from a real model, never decorative fake data.
3. Precision first: equation-heavy and exact (the GeeksforGeeks perceptron and gradient-descent articles are the minimum bar), with consistent notation across the whole course and a notation glossary.
4. Cut filler: if a sentence, image or animation doesn't teach something, remove it.
5. Learn by doing: every lesson ends with an interactive "you try it" (change a value and watch what happens) and a short check-your-understanding quiz.

## Curriculum tracks
A. Foundations: vectors, matrices, dot products, derivatives, the chain rule, and probability, taught only as far as the later lessons need them.
B. Classic ML: linear regression, the perceptron, logistic regression, loss functions, gradient descent (batch, stochastic and mini-batch), overfitting and regularization, train/validation/test splits.
C. Neural networks: the Multi-Layer Perceptron (MLP), activation functions, backpropagation fully worked by hand, initialization, optimizers (Stochastic Gradient Descent (SGD) with momentum, Adam), normalization.
D. The LLM pipeline (the signature track, following one input such as "what is the weather in Los Angeles" end to end): input text → tokenization → embedding → transformer → close-up of the transformer (attention, multi-head, MLP block, residuals, layer norm) → pretraining → backpropagation → alignment (supervised fine-tuning, Reinforcement Learning from Human Feedback (RLHF), Direct Preference Optimization (DPO)) → sampling (temperature, top-k, top-p) → final output. Each stage hands off visually to the next in a "robotic" assembly-line style that emphasizes how the data is transformed.
E. Beyond: Convolutional Neural Networks (CNNs), Recurrent Neural Networks (RNNs) and why attention replaced them, evaluation and benchmarks, scaling laws, interpretability, and agents and harnesses (stage 11: parameters, tools, harness tips for better agent performance).

## Interactive tools
- Tensor Inspector: click any arrow in a diagram to see the actual tensor, its shape and its values at that point in the pipeline.
- Step-through mode: run one forward or backward pass one operation at a time, with the matching equation highlighted.
- 3D Loss Landscape: gradient descent as a ball rolling over a real loss surface, with adjustable learning rate, momentum and starting point.
- Attention Explorer: heatmaps per head and layer for the user's own sentence.
- Train Your Own: in the desktop app, train a tiny model for real (PyTorch, CPU or GPU) with live loss curves and checkpoints. On the web, run tiny models genuinely in the browser where feasible (WebGPU, ONNX Runtime Web), otherwise replay recorded real training runs, always clearly labeled "replay".
- Playground: chat with the lesson model and the larger real-data model, with every token's probabilities visible.

## Data and models
- Lesson model: tiny, fast and fully inspectable. Real-data track: a larger model trained on Open-Meteo weather data and Wikipedia text.
- Gather data through official APIs and dumps (the Open-Meteo API, Wikipedia dumps), not by scraping HTML. Follow their licenses (Wikipedia text is CC BY-SA, Open-Meteo is CC BY 4.0) with attribution in the docs and the app.
- Training must be reproducible: fixed seeds, logged configs, saved checkpoints, and a model card for every model.

## Tech direction (propose better options if you see them)
- Core: Python 3.12, PyTorch, the `transparent_transformer` package, and pytest.
- Web: TypeScript, React and Vite; Three.js for 3D; KaTeX for equations; ONNX Runtime Web or WebGPU for in-browser inference.
- Desktop: Tauri with a bundled Python sidecar for real training.
- Content: lessons as Markdown + MDX with embedded interactive components, also readable straight on GitHub as a README-first course.
- Setup: Ubuntu terminal commands plus a complete list of everything to download.
- Tests: unit tests for every math function against hand-computed values, notebook and lesson-code execution checks, and visual regression for the UI.

## Design language
The platform and its website should feel like premium, award-level product design: unmistakably original, never template-like or generic AI-looking. References (borrow techniques, never copy layouts, assets or branding):
- apple.com and apple.com/airpods-pro: restraint, huge confident type, scroll-driven storytelling with pinned sections
- rive.app: state-machine animation, UI that reacts to the cursor
- igloo.inc and dogstudio.co: cinematic WebGL hero moments and section transitions
- bruno-simon.com: playful, explorable 3D
- 1minus1.com: study what makes it distinctive
Website: a scroll-driven story where the sentence "what is the weather in Los Angeles" gets split into tokens, glows into embedding vectors, flows through a glass transformer you can see inside, and comes out as an answer, with every number visible on hover.
App: calm, focused and readable, like a beautiful textbook come alive. Dark and light modes, a precise typographic system tuned for equations, one signature accent color, physics-based transitions between stages. Delight lives in "aha" moments: the first backward pass, the ball reaching the minimum, the first sampled token.
Use the emil-design-eng, Impeccable and taste-skill skills for every UI task, and run Impeccable's audit before calling UI work done.
Non-negotiable: 60 frames per second (fps) for 3D scenes on a mid-range laptop; Largest Contentful Paint (LCP) under 2.5 s; keyboard navigation; Web Content Accessibility Guidelines (WCAG) AA contrast; alt text and text equivalents for every visual; a reduced-motion fallback; sound off by default.

## How to work
- Build in phases with a review gate at the end of each. Stop at every gate and show me screenshots or recordings, a short summary and open questions.
- Build on what's already in the repo; don't rewrite working parts without asking.
- Correctness beats looks: verify every equation, number and claim, and cite papers and textbooks (for example Vaswani et al. 2017, "Attention Is All You Need"). If unsure, say so and check rather than guess.
- Write out acronyms in full with the acronym in parentheses the first time they appear in each lesson.
- README and docs: super visual, clear and slightly informal, with diagrams, GIFs, a course map, setup and a "Design" section. The MLP must be visible in the README itself.
- Keep replies to me concise and direct.

## Phases
0. Audit the existing repo, research, architecture, 3 visual concepts
1. Platform shell: course map, lesson format, notation system, progress
2. Track D (LLM pipeline) rebuilt on the new platform with Tensor Inspector
3. Tracks A–C with the 3D Loss Landscape and backpropagation step-through
4. Train Your Own (desktop real training, web in-browser or replay)
5. Track E, Attention Explorer, Playground, agent harness stage
6. Quizzes, exercises, accessibility pass
7. Website, desktop packaging, release