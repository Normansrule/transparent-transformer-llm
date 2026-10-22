"""Advanced 1: the training loop with early stopping keeps the best weights; the sizes are what they say."""
import numpy as np

from transparent_transformer import GPT
from transparent_transformer.config import Config
import pytest

from transparent_transformer import paths
from transparent_transformer.scaling import SIZES, books_corpus, config_for, full_loss, load_data, train_lm


def test_early_stopping_keeps_the_best_checkpoint():
    _, train, val = load_data()
    model = GPT(Config(vocab_size=768, context_length=16, d_model=16, n_heads=2, n_layers=1, d_ff=32))
    before = full_loss(model, val[:400])
    log = train_lm(model, train, val[:400], steps=60, batch=8, lr=3e-3, eval_every=20, verbose=False)
    assert abs(full_loss(model, val[:400]) - log["best_val"]) < 1e-6        # the model holds its best weights
    assert log["best_val"] < before


def test_the_ladder_spans_a_hundredfold_in_size():
    counts = [GPT(config_for(n)).num_parameters() for n in SIZES]
    assert counts == sorted(counts) and counts[0] < 40_000 and counts[-1] > 2_800_000
    assert GPT(config_for("lesson")).num_parameters() == 153_344


@pytest.mark.skipif(not (paths.ROOT / "data_books").exists(), reason="python data/get_books.py")
def test_the_books_are_one_paragraph_per_line():
    text = books_corpus()
    assert len(text) > 4_000_000 and "\n\n" not in text and "Emma" in text and "Ishmael" in text
