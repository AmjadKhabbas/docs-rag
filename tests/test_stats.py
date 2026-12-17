import pytest

from docs_rag.eval.stats import bootstrap_ci, paired_bootstrap


def test_ci_contains_mean_and_is_deterministic():
    vals = [1, 0, 1, 1, 0, 1, 1, 1, 0, 1]
    ci = bootstrap_ci(vals)
    assert ci.low <= ci.mean <= ci.high
    assert ci.mean == pytest.approx(0.7)
    assert bootstrap_ci(vals) == ci  # fixed seed


def test_ci_of_constant_is_a_point():
    ci = bootstrap_ci([1.0] * 20)
    assert (ci.low, ci.mean, ci.high) == (1.0, 1.0, 1.0)


def test_paired_detects_consistent_improvement():
    a = [1.0] * 40 + [0.0] * 5
    b = [0.0] * 40 + [0.0] * 5
    d = paired_bootstrap(a, b)
    assert d.significant and d.diff.low > 0 and d.p_value < 0.01
    assert (d.wins, d.losses) == (40, 0)


def test_paired_identical_systems_not_significant():
    a = [1, 0, 1, 1, 0] * 8
    d = paired_bootstrap(a, a)
    assert not d.significant and d.p_value == 1.0


def test_paired_requires_same_questions():
    with pytest.raises(ValueError):
        paired_bootstrap([1, 0], [1])


def test_empty_values_rejected():
    with pytest.raises(ValueError):
        bootstrap_ci([])
