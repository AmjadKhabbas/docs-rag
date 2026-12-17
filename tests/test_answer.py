from docs_rag.generation.answer import (
    NO_ANSWER_TEXT,
    Answerer,
    ModelAnswer,
    validate_citations,
)
from docs_rag.generation.prompt import SYSTEM_PROMPT, build_user_message

from fakes import FakeLLM, FakeRetriever, make_hit

HITS = [
    make_hit("bg#0", "tutorial/background-tasks.md", "Use BackgroundTasks.", dense=0.82),
    make_hit("mw#0", "tutorial/middleware.md", "Middleware runs per request.", dense=0.71),
]


def test_answer_with_valid_citations():
    llm = FakeLLM(
        ModelAnswer(answerable=True, answer="Use `BackgroundTasks` [1].", cited_sources=[1])
    )
    a = Answerer(FakeRetriever(HITS), llm, min_similarity=0.5).ask("run code after response?")
    assert a.answerable and a.abstain_reason is None
    assert [c.doc_path for c in a.citations] == ["tutorial/background-tasks.md"]
    assert a.top_similarity == 0.82
    assert a.usage.output_tokens == 20
    system, user = llm.prompts[0]
    assert system == SYSTEM_PROMPT
    assert '<source id="1" page="tutorial/background-tasks.md"' in user
    assert "<question>run code after response?</question>" in user


def test_low_similarity_abstains_without_calling_llm():
    llm = FakeLLM(AssertionError("LLM must not be called"))
    a = Answerer(FakeRetriever(HITS), llm, min_similarity=0.9).ask("bake bread?")
    assert not a.answerable
    assert a.abstain_reason == "low_similarity"
    assert a.text == NO_ANSWER_TEXT and a.citations == []
    assert llm.prompts == []


def test_gate_disabled_always_calls_llm():
    llm = FakeLLM(ModelAnswer(answerable=False, answer="Not covered.", cited_sources=[]))
    a = Answerer(FakeRetriever(HITS), llm, min_similarity=None).ask("bake bread?")
    assert len(llm.prompts) == 1
    assert not a.answerable and a.abstain_reason == "model" and a.citations == []


def test_model_declines_drops_any_citations():
    llm = FakeLLM(ModelAnswer(answerable=False, answer="Only partly [2].", cited_sources=[2]))
    a = Answerer(FakeRetriever(HITS), llm, min_similarity=None).ask("q")
    assert a.citations == []


def test_empty_retrieval_abstains():
    a = Answerer(FakeRetriever([]), FakeLLM(AssertionError()), min_similarity=None).ask("q")
    assert a.abstain_reason == "low_similarity"


def test_invented_citation_ids_are_removed_and_reported():
    raw = ModelAnswer(answerable=True, answer="A [1]. B [7]. C [1, 9].", cited_sources=[1, 7])
    text, valid, invalid = validate_citations(raw, n_sources=2)
    assert text == "A [1]. B . C [1]."
    assert valid == [1] and invalid == [7, 9]


def test_markers_missing_from_structured_list_still_count():
    raw = ModelAnswer(answerable=True, answer="A [1]. B [2].", cited_sources=[1])
    _, valid, invalid = validate_citations(raw, n_sources=2)
    assert valid == [1, 2] and invalid == []


def test_source_text_is_escaped_in_attributes():
    hit = make_hit("x#0", 'weird"path.md')
    assert 'page="weird&quot;path.md"' in build_user_message("q", [hit])
