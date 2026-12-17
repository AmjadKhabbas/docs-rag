from docs_rag.eval.judge import deterministic_scores
from docs_rag.generation.answer import Answer, Source


def _answer(answerable: bool, cited: list[str], invalid: list[int] | None = None) -> Answer:
    cites = [Source(id=i, doc_path=p, url="u", section="s") for i, p in enumerate(cited, 1)]
    return Answer(
        question="q",
        text="t",
        answerable=answerable,
        citations=cites,
        sources=cites,
        invalid_citations=invalid or [],
    )


def test_answered_with_right_and_wrong_pages():
    s = deterministic_scores(_answer(True, ["a.md", "b.md"]), relevant={"a.md"})
    assert s["abstention_correct"] == 1.0
    assert s["citation_precision"] == 0.5
    assert s["citation_hit"] == 1.0


def test_answered_without_citations_scores_zero_precision():
    s = deterministic_scores(_answer(True, []), relevant={"a.md"})
    assert s["citation_precision"] == 0.0 and s["citation_hit"] == 0.0


def test_wrongly_abstaining_on_answerable():
    s = deterministic_scores(_answer(False, []), relevant={"a.md"})
    assert s["abstention_correct"] == 0.0
    assert s["citation_precision"] is None  # not applicable when it didn't answer


def test_correct_abstention_and_wrong_answer_on_unanswerable():
    assert deterministic_scores(_answer(False, []), relevant=[])["abstention_correct"] == 1.0
    assert deterministic_scores(_answer(True, ["a.md"]), relevant=[])["abstention_correct"] == 0.0


def test_invalid_citations_counted():
    assert deterministic_scores(_answer(True, ["a.md"], [7, 9]), {"a.md"})["invalid_citations"] == 2
