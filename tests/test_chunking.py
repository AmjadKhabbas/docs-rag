from docs_rag.ingest.chunking import chunk_markdown, doc_url

DOC = """# First Steps { #first-steps }

Intro paragraph about FastAPI.

{* ../../docs_src/first_steps/tutorial001.py *}

## Run it

```python
# this is a comment, not a heading
app = FastAPI()
```

### Check it

Open your browser.
"""


def test_heading_paths_and_code_fences():
    chunks = chunk_markdown(DOC, "tutorial/first-steps.md")
    paths = [c.heading_path for c in chunks]
    assert paths == [
        ["First Steps"],
        ["First Steps", "Run it"],
        ["First Steps", "Run it", "Check it"],
    ]
    # The `#` comment inside the code block must stay in the "Run it" chunk.
    assert "# this is a comment" in chunks[1].text


def test_breadcrumb_prefix_and_include_stripped():
    chunks = chunk_markdown(DOC, "tutorial/first-steps.md")
    assert chunks[2].text.startswith("[First Steps > Run it > Check it]\n")
    assert all("{*" not in c.text for c in chunks)
    assert all(c.title == "First Steps" for c in chunks)


def test_long_section_respects_max_chars_with_overlap():
    paragraphs = [f"Paragraph {i}. " + "word " * 40 for i in range(20)]
    md = "# Big\n\n" + "\n\n".join(paragraphs)
    chunks = chunk_markdown(md, "big.md", max_chars=600, overlap_chars=250)
    assert len(chunks) > 1
    assert all(len(c.text) <= 600 for c in chunks)
    # Overlap: the last paragraph of chunk N reappears at the start of chunk N+1.
    last_para = chunks[0].text.split("\n\n")[-1]
    assert last_para in chunks[1].text


def test_oversized_block_is_hard_split():
    md = "# Code\n\n```\n" + "\n".join(f"line_{i} = {i}" for i in range(400)) + "\n```\n"
    chunks = chunk_markdown(md, "code.md", max_chars=500)
    assert len(chunks) > 1
    assert all(len(c.text) <= 500 for c in chunks)


def test_chunk_ids_unique_and_stable():
    a = chunk_markdown(DOC, "x.md")
    b = chunk_markdown(DOC, "x.md")
    assert [c.id for c in a] == [c.id for c in b]
    assert len({c.id for c in a}) == len(a)


def test_html_stripped_from_headings():
    md = '# Params\n\n## Data <dfn title="x">conversion</dfn> { #data }\n\nBody.'
    chunks = chunk_markdown(md, "p.md")
    assert chunks[-1].heading_path == ["Params", "Data conversion"]


def test_doc_url():
    assert doc_url("index.md") == "https://fastapi.tiangolo.com/"
    assert doc_url("tutorial/index.md") == "https://fastapi.tiangolo.com/tutorial/"
    assert (
        doc_url("tutorial/first-steps.md") == "https://fastapi.tiangolo.com/tutorial/first-steps/"
    )


def test_chunk_directory_skips_internal_and_excluded_files(tmp_path):
    from docs_rag.ingest.chunking import chunk_directory

    (tmp_path / "index.md").write_text("# Home\n\nWelcome.\n", encoding="utf-8")
    (tmp_path / "_llm-test.md").write_text("# Internal\n\nFixture.\n", encoding="utf-8")
    (tmp_path / "release-notes.md").write_text("# Notes\n\n0.1.0\n", encoding="utf-8")
    excluded = frozenset({"release-notes.md"})
    assert {c.doc_path for c in chunk_directory(tmp_path, exclude=excluded)} == {"index.md"}
