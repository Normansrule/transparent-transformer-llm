PY ?= python3

.PHONY: math app desktop efficiency inside rlhf reward distill self-improve compare flashcards eval copy-drill intro scrape corpus report real web notebooks homework classroom help setup data tokenizer pretrain sft dpo train trace visuals docs tour chat test all clean tool-use serve ngram advanced readability backprop flagship-chat

help:  ## list every command
	@grep -E "^[a-z-]+:.*##" Makefile | sed "s/:.*## /\t/" | expand -t 12

setup:  ## install the two dependencies
	$(PY) -m pip install -r requirements.txt

data:  ## write the three datasets (lesson track: made-up data; real track: from your scrape)
	@if [ "$$TT_MODEL" = "real" ]; then $(PY) data_real/build_corpus.py; else $(PY) data/make_corpus.py; fi

tokenizer:  ## stage 2: learn the Byte Pair Encoding (BPE) merges
	$(PY) -m transparent_transformer.pretrain --tokenizer-only

pretrain:  ## stage 6: train the base model (about 3 minutes)
	$(PY) -m transparent_transformer.pretrain

sft:  ## stage 8a: Supervised Fine-Tuning (SFT)
	$(PY) -m transparent_transformer.alignment sft

dpo:  ## stage 8b: Direct Preference Optimization (DPO)
	$(PY) -m transparent_transformer.alignment dpo

train: data tokenizer pretrain sft dpo  ## everything from scratch (about 4 minutes)

scrape:  ## FIELD TRIP: download real climate numbers and Wikipedia text (slow on purpose, resumable)
	$(PY) -m scrape.run

corpus:  ## turn scraped facts into training files
	$(PY) data_real/build_corpus.py

report:  ## grade the real-data model against the scraped truth
	TT_MODEL=real $(PY) -m transparent_transformer.evaluate

real:  ## the whole field trip after scraping: corpus, training, report card, website export
	$(PY) data_real/build_corpus.py
	TT_MODEL=real $(MAKE) tokenizer pretrain sft dpo
	TT_MODEL=real $(PY) -m transparent_transformer.evaluate
	TT_MODEL=real $(PY) -m transparent_transformer.trace --fast > /dev/null
	TT_MODEL=real $(PY) tools/export_web.py

trace:  ## follow one prompt through all ten stages
	$(PY) -m transparent_transformer.trace

visuals:  ## redraw the animated diagrams from the real numbers
	$(PY) -m transparent_transformer.trace --fast > /dev/null
	$(PY) tools/make_visuals.py
	$(PY) tools/make_frames.py

docs: visuals  ## paste real script output into every stage page
	$(PY) tools/refresh_docs.py

web:  ## export the model so the website can run it in the browser
	$(PY) tools/export_web.py

notebooks:  ## rebuild and execute one notebook per lesson (pip install nbformat nbclient ipykernel)
	$(PY) tools/make_notebooks.py

homework:  ## grade classroom/exercises
	$(PY) classroom/check.py

classroom: docs web notebooks  ## refresh EVERYTHING students see, after retraining

intro:  ## re-record the README's intro.gif from docs/intro.html (pip install playwright; sudo apt install ffmpeg)
	$(PY) tools/record_intro.py intro
	$(PY) tools/record_intro.py perceptron

copy-drill:  ## stage 11 experiment: train the copy skill on 1,400 random names (see stages/11_harness)
	$(PY) data/make_corpus.py --copy-drill
	$(MAKE) sft dpo

math:  ## check every equation in math/ against the code (about 2 seconds)
	$(PY) math/verify.py

landscape:  ## replay pretraining and measure the real 3D loss landscape for the 3D lab (about 6 minutes)
	$(PY) tools/make_landscape.py

angles:  ## rebuild the angles pages' matrix, references and explorer, then re-measure every number (about 20 seconds)
	$(PY) tools/make_angles.py
	$(PY) angles/measure.py

app:  ## run the studio on this computer (opens your browser)
	$(PY) app.py

desktop:  ## build the desktop app for this computer (needs Node.js 20+)
	cd desktop && npm install && npm run dist

efficiency:  ## LoRA versus full fine-tuning, and quantization (about 3 minutes)
	$(PY) -m transparent_transformer.efficiency

inside:  ## interpretability: causal tracing + a sparse autoencoder (about 2 minutes)
	$(PY) -m transparent_transformer.interpret

rlhf:  ## stage 8g: REINFORCE against the reward model, with and without a KL penalty (about 4 minutes)
	$(PY) -m transparent_transformer.rlhf

reward:  ## stage 8f: train a reward model and compare best-of-8 selection (about 3 minutes)
	$(PY) -m transparent_transformer.reward_model

distill:  ## stage 8e: distil the harness's skill into the weights (about 4 minutes)
	$(PY) -m transparent_transformer.distill

self-improve:  ## stage 8d: sample, grade against the constitution, train on best vs worst (about 6 minutes)
	$(PY) -m transparent_transformer.self_improve

compare:  ## same questions for this model, Claude and ChatGPT (set ANTHROPIC_API_KEY / OPENAI_API_KEY)
	$(PY) tools/compare_assistants.py

eval:  ## measure every harness trick on 45 fixed test questions
	$(PY) -m transparent_transformer.agent_eval

tool-use:  ## stage 12: fine-tune the aligned model to write its own tool calls, then measure base vs aligned vs tools (about 5 minutes)
	$(PY) -m transparent_transformer.tool_use train
	$(PY) -m transparent_transformer.tool_use eval

serve:  ## stage 12: serve every checkpoint with Ollama's API on port 11434
	$(PY) -m transparent_transformer.serve

flagship-chat:  ## advanced 9: teach the flagship "who is speaking?" as a LoRA add-on, and pack it for the browser (about an hour; no flagship training needed)
	$(PY) -m transparent_transformer.flagship_chat
	$(PY) tools/export_chat.py

backprop:  ## stage 7 by hand: the classic 2-2-1 example, a tiny GradientTape, Iris and the model's tensors (seconds)
	$(PY) -m transparent_transformer.backprop_by_hand

readability:  ## grade level of every lesson page (Flesch-Kincaid); fails if one is above the target
	$(PY) tools/readability.py --check

advanced:  ## the advanced track: scaling (weather + novels), the modern block, fast decoding, experts, long context, other model families, the flagship (several hours)
	$(PY) data/get_books.py
	$(PY) -m transparent_transformer.scaling
	$(PY) -m transparent_transformer.scaling --corpus books
	$(PY) -m transparent_transformer.modern --corpus books
	$(PY) -m transparent_transformer.inference
	$(PY) -m transparent_transformer.long_context
	$(PY) -m transparent_transformer.moe
	$(PY) -m transparent_transformer.ngram --books
	$(PY) -m transparent_transformer.recurrent
	$(PY) -m transparent_transformer.recurrent --copy
	$(PY) -m transparent_transformer.recurrent --longer
	$(PY) -m transparent_transformer.hybrid --study
	$(PY) -m transparent_transformer.hybrid --flagship
	$(PY) -m transparent_transformer.hybrid --flagship attention
	$(PY) -m transparent_transformer.hybrid --long
	$(PY) -m transparent_transformer.hybrid --flagship hybrid --steps 9000
	$(PY) -m transparent_transformer.hybrid --flagship attention --steps 9000
	$(PY) data/get_library.py
	$(PY) -m transparent_transformer.hybrid --flagship hybrid --corpus library --steps 9000
	$(PY) -m transparent_transformer.hybrid --flagship attention --corpus library --steps 9000
	$(PY) -m transparent_transformer.hybrid --distill
	$(PY) -m transparent_transformer.hybrid --flagship hybrid --corpus library --steps 9000 --more
	$(PY) -m transparent_transformer.hybrid --flagship attention --corpus library --steps 9000 --more
	$(PY) -m transparent_transformer.flagship_chat
	$(PY) tools/export_flagship.py
	$(PY) tools/export_chat.py
	node tools/bench_flagship.js
	$(PY) tools/make_advanced.py

ngram:  ## a 1948 baseline: n-gram models vs the transformer on the same validation text (about 10 seconds)
	$(PY) -m transparent_transformer.ngram

flashcards:  ## rebuild the flip-card page, the GitHub decks and the Anki files from flashcards/cards.json
	$(PY) tools/make_flashcards.py

tour:  ## run all ten stage demos back to back
	@for d in stages/*/; do echo; echo "=== $$d"; $(PY) $$d/run.py || exit 1; done

chat:  ## talk to the aligned model
	$(PY) chat.py

test:  ## prove the hand-written gradients are right
	$(PY) -m pytest -q

all: train classroom test  ## retrain, redraw, retest

clean:  ## delete trained weights (the next make train rebuilds them)
	rm -f artifacts/*.npz artifacts/*.json
