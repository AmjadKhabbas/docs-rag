"""Structure-aware Markdown chunking.

Strategy:
1. Split each document into sections at Markdown headings, tracking the heading
   path (e.g. "Path Parameters > Data validation"). Code fences are respected, so a
   `#` comment inside a code block is never mistaken for a heading.
2. Split each section into blocks (paragraphs, or whole code blocks).
3. Greedily pack blocks into chunks up to `max_chars`, carrying trailing blocks
   forward as overlap so context isn't lost at chunk boundaries.
4. Prefix every chunk with its heading breadcrumb. This "contextual header" gives
   both the embedding model and BM25 the topic of chunks that never repeat it.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

from docs_rag.config import CHUNK_MAX_CHARS, CHUNK_OVERLAP_CHARS, EXCLUDED_DOCS, FASTAPI_SITE

HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
FENCE_RE = re.compile(r"^\s*(`{3,}|~{3,})")
# FastAPI docs embed source files with mkdocs directives like `{* ../../docs_src/x.py hl[3] *}`.
INCLUDE_RE = re.compile(r"^\s*\{\*.*\*\}\s*$")
# Strip heading anchors like "First Steps { #first-steps }".
ANCHOR_RE = re.compile(r"\s*\{\s*#[^}]*\}\s*$")
HTML_TAG_RE = re.compile(r"<[^>]+>")


@dataclass
class Chunk:
    id: str
    doc_path: str
    url: str
    title: str
    heading_path: list[str]
    text: str


@dataclass
class _Section:
    headings: list[str]
    lines: list[str]


def _split_sections(markdown: str) -> list[_Section]:
    sections: list[_Section] = []
    stack: list[tuple[int, str]] = []  # (level, heading text)
    current = _Section(headings=[], lines=[])
    fence: str | None = None

    for line in markdown.splitlines():
        fence_match = FENCE_RE.match(line)
        if fence_match:
            marker = fence_match.group(1)
            if fence is None:
                fence = marker
            elif marker.startswith(fence[0]) and len(marker) >= len(fence):
                fence = None
            current.lines.append(line)
            continue

        heading = HEADING_RE.match(line) if fence is None else None
        if heading:
            sections.append(current)
            level = len(heading.group(1))
            title = HTML_TAG_RE.sub("", ANCHOR_RE.sub("", heading.group(2))).strip()
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, title))
            current = _Section(headings=[h for _, h in stack], lines=[])
            continue

        if fence is None and INCLUDE_RE.match(line):
            continue
        current.lines.append(line)

    sections.append(current)
    return [s for s in sections if "\n".join(s.lines).strip()]


def _split_blocks(lines: list[str]) -> list[str]:
    """Paragraphs split on blank lines; a fenced code block is always one block."""
    blocks: list[str] = []
    buf: list[str] = []
    fence: str | None = None

    def flush() -> None:
        text = "\n".join(buf).strip()
        if text:
            blocks.append(text)
        buf.clear()

    for line in lines:
        fence_match = FENCE_RE.match(line)
        if fence_match:
            marker = fence_match.group(1)
            if fence is None:
                flush()
                fence = marker
                buf.append(line)
                continue
            if marker.startswith(fence[0]) and len(marker) >= len(fence):
                buf.append(line)
                fence = None
                flush()
                continue
        if fence is None and not line.strip():
            flush()
        else:
            buf.append(line)
    flush()
    return blocks


def _hard_split(block: str, max_chars: int) -> list[str]:
    """Split an oversized block on line boundaries (falling back to raw slicing)."""
    pieces: list[str] = []
    buf = ""
    for line in block.splitlines(keepends=True):
        while len(line) > max_chars:
            if buf:
                pieces.append(buf)
                buf = ""
            pieces.append(line[:max_chars])
            line = line[max_chars:]
        if len(buf) + len(line) > max_chars and buf:
            pieces.append(buf)
            buf = ""
        buf += line
    if buf:
        pieces.append(buf)
    return [p.strip() for p in pieces if p.strip()]


def _pack(blocks: list[str], max_chars: int, overlap_chars: int) -> list[str]:
    units: list[str] = []
    for b in blocks:
        units.extend(_hard_split(b, max_chars) if len(b) > max_chars else [b])

    chunks: list[str] = []
    current: list[str] = []
    size = 0
    for unit in units:
        added = len(unit) + (2 if current else 0)
        if current and size + added > max_chars:
            chunks.append("\n\n".join(current))
            # Carry trailing blocks forward as overlap, as long as they fit the budget.
            carry: list[str] = []
            carry_size = 0
            for prev in reversed(current):
                if carry_size + len(prev) > overlap_chars:
                    break
                carry.insert(0, prev)
                carry_size += len(prev) + 2
            if carry_size + len(unit) > max_chars:
                carry = []
            current = carry
            size = sum(len(c) for c in current) + 2 * max(len(current) - 1, 0)
            added = len(unit) + (2 if current else 0)
        current.append(unit)
        size += added
    if current:
        chunks.append("\n\n".join(current))
    return chunks


def doc_url(rel_path: str) -> str:
    """Map 'tutorial/first-steps.md' -> https://fastapi.tiangolo.com/tutorial/first-steps/."""
    stem = rel_path.removesuffix(".md")
    if stem == "index":
        return FASTAPI_SITE
    if stem.endswith("/index"):
        stem = stem.removesuffix("/index")
    return f"{FASTAPI_SITE}{stem}/"


def chunk_markdown(
    markdown: str,
    doc_path: str,
    max_chars: int = CHUNK_MAX_CHARS,
    overlap_chars: int = CHUNK_OVERLAP_CHARS,
) -> list[Chunk]:
    sections = _split_sections(markdown)
    title = next((s.headings[0] for s in sections if s.headings), Path(doc_path).stem)
    url = doc_url(doc_path)

    chunks: list[Chunk] = []
    for section in sections:
        breadcrumb = " > ".join(section.headings) or title
        header = f"[{breadcrumb}]\n"
        body_budget = max(max_chars - len(header), 200)
        for body in _pack(_split_blocks(section.lines), body_budget, overlap_chars):
            chunks.append(
                Chunk(
                    id=f"{doc_path}#{len(chunks)}",
                    doc_path=doc_path,
                    url=url,
                    title=title,
                    heading_path=list(section.headings),
                    text=header + body,
                )
            )
    return chunks


def chunk_directory(root: Path, exclude: frozenset[str] = EXCLUDED_DOCS) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(root.rglob("*.md")):
        rel = path.relative_to(root).as_posix()
        # Underscore-prefixed files (e.g. `_llm-test.md`) are internal fixtures,
        # not published documentation.
        if rel in exclude or any(part.startswith("_") for part in Path(rel).parts):
            continue
        chunks.extend(chunk_markdown(path.read_text(encoding="utf-8"), rel))
    return chunks


def write_jsonl(chunks: list[Chunk], out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(asdict(c), ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[Chunk]:
    with path.open(encoding="utf-8") as f:
        return [Chunk(**json.loads(line)) for line in f if line.strip()]
