from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DOCS_DIR = DATA_DIR / "raw" / "fastapi"
CHUNKS_PATH = DATA_DIR / "chunks.jsonl"

FASTAPI_ZIP_URL = "https://codeload.github.com/fastapi/fastapi/zip/refs/heads/master"
FASTAPI_DOCS_PREFIX = "docs/en/docs/"
FASTAPI_SITE = "https://fastapi.tiangolo.com/"

# Chunking: sizes are in characters (~4 chars per token).
CHUNK_MAX_CHARS = 1500
CHUNK_OVERLAP_CHARS = 200
