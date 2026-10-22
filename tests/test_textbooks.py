"""The two textbook additions: beam search (sampling.py) and the n-gram baseline (ngram.py)."""
import numpy as np

from transparent_transformer import GPT, BPETokenizer, paths
from transparent_transformer.ngram import NGram
from transparent_transformer.sampling import beam_search, generate, sequence_score


def test_beam_of_width_one_is_greedy_and_scores_are_true_log_probabilities():
    tok, model = BPETokenizer.load(paths.TOKENIZER), GPT.load(paths.BASE_MODEL)
    ids = tok.encode("The climate of Oslo")
    greedy = generate(model, ids, max_new_tokens=12, temperature=0)
    score, new, _ = beam_search(model, ids, beam_width=1, max_new_tokens=12)[0]
    assert new == greedy
    assert abs(score - sequence_score(model, ids, new)) < 1e-4
    beams = beam_search(model, ids, beam_width=4, max_new_tokens=12)
    assert len(beams) == 4 and [b[0] for b in beams] == sorted((b[0] for b in beams), reverse=True)
    assert abs(beams[0][0] - sequence_score(model, ids, beams[0][1])) < 1e-4


def test_ngram_is_a_proper_distribution_and_more_context_helps():
    text = (paths.DATA / "pretrain.txt").read_text()[:20000]
    tok = BPETokenizer.load(paths.TOKENIZER)
    ids = tok.encode(text)
    V = GPT.load(paths.BASE_MODEL).cfg.vocab_size
    train, held = ids[:-800], ids[-800:]
    one, three = NGram(1, V).fit(train).tune(held), NGram(3, V).fit(train).tune(held)
    assert abs(three.lambdas.sum() - 1) < 1e-9
    for ctx in (tuple(train[-2:]), (5, 6)):                               # a seen context, and one never seen
        assert abs(sum(three.prob(ctx, t) for t in range(V)) - 1) < 1e-6    # smoothing keeps it a distribution
    assert three.loss(held) < one.loss(held) < np.log(V)                   # context helps; counting beats guessing
