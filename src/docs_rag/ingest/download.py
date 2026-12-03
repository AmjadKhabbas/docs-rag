"""Download the English FastAPI docs (Markdown sources) from GitHub."""

from __future__ import annotations

import io
import urllib.request
import zipfile
from pathlib import Path

from docs_rag.config import FASTAPI_DOCS_PREFIX, FASTAPI_ZIP_URL, RAW_DOCS_DIR


def download_fastapi_docs(dest: Path = RAW_DOCS_DIR, url: str = FASTAPI_ZIP_URL) -> int:
    """Fetch the repo archive and extract only docs/en/docs/**/*.md into `dest`.

    Returns the number of Markdown files written.
    """
    req = urllib.request.Request(url, headers={"User-Agent": "docs-rag/0.1"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        archive = zipfile.ZipFile(io.BytesIO(resp.read()))

    dest = dest.resolve()
    dest.mkdir(parents=True, exist_ok=True)
    written = 0
    for name in archive.namelist():
        # Archive entries look like "fastapi-master/docs/en/docs/tutorial/first-steps.md".
        _, _, inner = name.partition("/")
        if not inner.startswith(FASTAPI_DOCS_PREFIX) or not inner.endswith(".md"):
            continue
        rel = inner[len(FASTAPI_DOCS_PREFIX) :]
        target = (dest / rel).resolve()
        if not target.is_relative_to(dest):  # guard against path traversal in the archive
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(archive.read(name))
        written += 1
    return written
