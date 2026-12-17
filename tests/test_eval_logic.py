import math

from docs_rag.eval.cutoff import choose_cutoff, rates, stratified_split
from docs_rag.eval.gate import GATE_TOLERANCE, check, summarise


def test_gate_passes_within_tolerance_and_fails_beyond():
    base = {"hit@5": 0.95, "recall@5": 0.90, "mrr": 0.80}
    within = {"hit@5": 0.95 - GATE_TOLERANCE, "recall@5": 0.95, "mrr": 0.80}
    assert all(r.passed for r in check(within, base))
    beyond = {"hit@5": 0.95, "recall@5": 0.90, "mrr": 0.80 - GATE_TOLERANCE - 0.001}
    failed = [r.metric for r in check(beyond, base) if not r.passed]
    assert failed == ["mrr"]


def test_summarise_means():
    rows = [
        {"hit@5": 1.0, "recall@5": 0.5, "mrr": 1.0},
        {"hit@5": 0.0, "recall@5": 0.5, "mrr": 0.5},
    ]
    assert summarise(rows) == {"hit@5": 0.5, "recall@5": 0.5, "mrr": 0.75}


def test_cutoff_keeps_required_share_of_answerable():
    rows = [(0.9, True), (0.8, True), (0.7, True), (0.6, True), (0.65, False), (0.3, False)]
    c = choose_cutoff(rows, min_keep=0.75)
    kept, caught = rates(rows, c)
    assert c == 0.7 and kept == 0.75 and caught == 1.0


def test_cutoff_zero_when_nothing_qualifies_and_nan_for_empty_class():
    assert choose_cutoff([(0.5, True)], min_keep=1.0) == 0.5
    assert choose_cutoff([], min_keep=0.9) == 0.0
    assert math.isnan(rates([(0.5, True)], 0.4)[1])


def test_split_is_stratified_and_deterministic():
    qs = [{"q": i, "relevant": ["a.md"] if i < 10 else []} for i in range(14)]
    tune, test = stratified_split(qs, seed=1)
    assert stratified_split(qs, seed=1) == (tune, test)
    assert sum(bool(q["relevant"]) for q in tune) == 5
    assert sum(not q["relevant"] for q in tune) == 2
    assert {q["q"] for q in tune} | {q["q"] for q in test} == set(range(14))
