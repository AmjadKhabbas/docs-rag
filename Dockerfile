# Self-contained image: docs, chunks, vector index and model weights are baked in at
# build time, so a container starts serving without network access to GitHub or the
# Hugging Face Hub. Only /ask needs outbound access (to the Anthropic API).
#
#   docker build -t docs-rag .
#   docker run -p 8000:8000 -e ANTHROPIC_API_KEY=... docs-rag
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.cache/huggingface

WORKDIR /app

# CPU-only PyTorch first: the default wheel bundles CUDA and is ~2 GB larger.
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu

# Dependencies change less often than code, so install them in their own layer.
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install -e .

COPY scripts ./scripts
COPY evals ./evals

# Build the corpus and index into the image (also downloads the embedding and
# reranker weights into HF_HOME).
RUN python scripts/ingest.py \
 && python scripts/build_index.py \
 && python -c "from docs_rag.retrieval.rerank import Reranker; Reranker().model"

# Everything the app needs is now local: stop the Hub lookups made at model load.
ENV HF_HUB_OFFLINE=1

RUN useradd --create-home --uid 10001 app && chown -R app /app
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/readyz')"
CMD ["uvicorn", "docs_rag.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
