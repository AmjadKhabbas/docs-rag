import json
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
# Override with DOCS_RAG_DATA_DIR to keep the corpus and index outside the checkout.
DATA_DIR = Path(os.environ.get("DOCS_RAG_DATA_DIR", PROJECT_ROOT / "data"))
RAW_DOCS_DIR = DATA_DIR / "raw" / "fastapi"
CHUNKS_PATH = DATA_DIR / "chunks.jsonl"

# Pinned to a release so the corpus (and therefore every eval number) is reproducible.
# Bump deliberately: re-run ingest, build_index and the evals, then re-record baselines.
FASTAPI_VERSION = os.environ.get("DOCS_RAG_FASTAPI_VERSION", "0.167.0")
FASTAPI_ZIP_URL = f"https://codeload.github.com/fastapi/fastapi/zip/refs/tags/{FASTAPI_VERSION}"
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
# Off: the eval shows no quality gain for ~5x latency on this corpus.
RERANK_BY_DEFAULT = False

# Evaluation
EVALS_DIR = PROJECT_ROOT / "evals"
QUESTIONS_PATH = EVALS_DIR / "questions.jsonl"
RETRIEVAL_BASELINE_PATH = EVALS_DIR / "retrieval_baseline.json"

# Answer generation
ANSWER_MODEL = os.environ.get("DOCS_RAG_ANSWER_MODEL", "claude-opus-5-5")
# Opus 5.5 defaults to "medium"; set explicitly so behaviour doesn't drift with defaults.
ANSWER_EFFORT = os.environ.get("DOCS_RAG_ANSWER_EFFORT", "medium")
ANSWER_K = int(os.environ.get("DOCS_RAG_ANSWER_K", "5"))  # chunks shown to the model
# Abstain before calling the LLM when the best dense cosine similarity is below this.
# Tuned by scripts/tune_cutoff.py, which writes evals/cutoff.json; the env var
# overrides it ("off" disables the gate).
CUTOFF_PATH = EVALS_DIR / "cutoff.json"


def _load_min_similarity() -> float | None:
    env = os.environ.get("DOCS_RAG_MIN_SIMILARITY", "").strip().lower()
    if env == "off":
        return None
    if env:
        return float(env)
    if CUTOFF_PATH.exists():
        return float(json.loads(CUTOFF_PATH.read_text(encoding="utf-8"))["min_dense_similarity"])
    return None


MIN_DENSE_SIMILARITY: float | None = _load_min_similarity()
# The judge grades the answerer, so it defaults to the same (strongest) model.
JUDGE_MODEL = os.environ.get("DOCS_RAG_JUDGE_MODEL", "claude-opus-5-5")
ANSWER_RUNS_DIR = EVALS_DIR / "runs"

# Service
# /ask calls a paid API, so it is rate limited per client (token bucket). "off" disables.
ASK_RATE_PER_MIN = os.environ.get("DOCS_RAG_ASK_RATE_PER_MIN", "20")
ASK_BURST = int(os.environ.get("DOCS_RAG_ASK_BURST", "5"))
# Behind a reverse proxy (Azure Container Apps ingress, nginx) the socket peer is the
# proxy, so the client is the first X-Forwarded-For hop. Only trust that header when a
# proxy you control sets it; otherwise clients can spoof it to dodge the limit.
TRUST_FORWARDED_FOR = os.environ.get("DOCS_RAG_TRUST_FORWARDED_FOR", "0") == "1"
# "json" for one JSON object per log line (log aggregators), anything else for plain text.
LOG_FORMAT = os.environ.get("DOCS_RAG_LOG_FORMAT", "text")
