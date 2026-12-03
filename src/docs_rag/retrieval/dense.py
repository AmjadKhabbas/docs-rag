"""Dense retrieval: sentence-transformers embeddings stored in a persistent Chroma collection.

We compute embeddings ourselves (rather than letting Chroma call a model) so the
embedding step is explicit, swappable, and identical at index and query time.
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import cached_property

import chromadb

from docs_rag.config import (
    CHROMA_COLLECTION,
    CHROMA_DIR,
    EMBED_MODEL,
    EMBED_QUERY_PREFIX,
)
from docs_rag.ingest.chunking import Chunk


class Embedder:
    def __init__(self, model_name: str = EMBED_MODEL, query_prefix: str = EMBED_QUERY_PREFIX):
        self.model_name = model_name
        self.query_prefix = query_prefix

    @cached_property
    def model(self):
        from sentence_transformers import SentenceTransformer  # slow import, load lazily

        return SentenceTransformer(self.model_name)

    def embed_passages(self, texts: Sequence[str], batch_size: int = 64) -> list[list[float]]:
        vecs = self.model.encode(
            list(texts),
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=True,
        )
        return vecs.tolist()

    def embed_query(self, query: str) -> list[float]:
        vec = self.model.encode(self.query_prefix + query, normalize_embeddings=True)
        return vec.tolist()


class DenseIndex:
    def __init__(self, embedder: Embedder | None = None, path=CHROMA_DIR, name=CHROMA_COLLECTION):
        self.embedder = embedder or Embedder()
        self.client = chromadb.PersistentClient(path=str(path))
        self.name = name

    @property
    def collection(self):
        return self.client.get_or_create_collection(
            self.name,
            metadata={"hnsw:space": "cosine", "embed_model": self.embedder.model_name},
        )

    def build(self, chunks: Sequence[Chunk], batch_size: int = 512) -> None:
        """Rebuild the collection from scratch."""
        if any(c.name == self.name for c in self.client.list_collections()):
            self.client.delete_collection(self.name)
        collection = self.collection
        embeddings = self.embedder.embed_passages([c.text for c in chunks])
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size]
            collection.add(
                ids=[c.id for c in batch],
                embeddings=embeddings[start : start + batch_size],
                documents=[c.text for c in batch],
                metadatas=[{"doc_path": c.doc_path, "url": c.url, "title": c.title} for c in batch],
            )

    def count(self) -> int:
        return self.collection.count()

    def search(self, query: str, k: int = 10) -> list[tuple[str, float]]:
        """Top-k (chunk id, cosine similarity) pairs, best first."""
        res = self.collection.query(
            query_embeddings=[self.embedder.embed_query(query)],
            n_results=k,
            include=["distances"],
        )
        return [(cid, 1.0 - dist) for cid, dist in zip(res["ids"][0], res["distances"][0])]
