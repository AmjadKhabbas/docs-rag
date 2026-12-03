from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DOCS_DIR = DATA_DIR / "raw" / "fastapi"
CHUNKS_PATH = DATA_DIR / "chunks.jsonl"

FASTAPI_ZIP_URL = "https://codeload.github.com/fastapi/fastapi/zip/refs/heads/master"
FASTAPI_DOCS_PREFIX = "docs/en/docs/"
FASTAPI_SITE = "https://fastapi.tiangolo.com/"
# Pages left out of the corpus. The changelog is ~46% of all chunks, is dense with
# feature keywords, and describes past behaviour, so it outranks the current docs
# and would ground answers in outdated information.
EXCLUDED_DOCS = frozenset({"release-notes.md"})

# Chunking: sizes are in characters (~4 chars per token).
CHUNK_MAX_CHARS = 1500
CHUNK_OVERLAP_CHARS = 200

# Retrieval
CHROMA_DIR = DATA_DIR / "chroma"
CHROMA_COLLECTION = "fastapi_docs"
# Small, strong, CPU-friendly embedding model (384 dims). BGE wants an instruction
# prefix on queries only, not on passages.
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
EMBED_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
# Reciprocal Rank Fusion constant (Cormack et al., 2009).
RRF_K = 60
# Cross-encoder reranker trained on MS MARCO passage ranking. Small enough for CPU.
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
# How many fused candidates the reranker sees.
RERANK_CANDIDATES = 30
