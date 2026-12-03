"""The embedding model and the persisted vector index.

Both are **local**. Embeddings come from a sentence-transformers model that
runs on this machine, so policy retrieval needs no API key and no network once
the model is cached — the agent's grounding does not depend on a second
provider. The index is a Chroma directory under `var/`.

The embedding model is fixed and independent of the chat model. The index is
built once with one model; letting a caller switch would silently invalidate
every stored vector, since distances between vectors from different models are
meaningless.

Loading the model takes a few seconds and a few hundred MB of RAM, so it is
cached per process and loaded lazily — importing this module is cheap, and a
deployment that never answers a policy question never pays for it.
"""
from __future__ import annotations

from functools import lru_cache

from langchain_core.embeddings import Embeddings

from app.agent.config import VECTOR_COLLECTION, VECTOR_STORE_DIR
from app.core.config import settings
from app.core.logging import get_logger

logger = get_logger("app.agent.rag.store")


@lru_cache(maxsize=1)
def get_embeddings() -> Embeddings:
    """The local embedding model, loaded once per process."""
    from langchain_huggingface import HuggingFaceEmbeddings

    logger.info("loading_embedding_model", extra={"model": settings.embedding_model})
    return HuggingFaceEmbeddings(
        model_name=settings.embedding_model,
        # Normalised vectors make cosine similarity a plain dot product, which
        # is what Chroma's relevance scores assume.
        encode_kwargs={"normalize_embeddings": True},
    )


def get_vector_store(embeddings: Embeddings | None = None):
    """Open (or create) the persisted index.

    `embeddings` is injectable so tests can use a cheap deterministic stand-in
    instead of loading a real model.
    """
    from langchain_chroma import Chroma

    VECTOR_STORE_DIR.mkdir(parents=True, exist_ok=True)
    return Chroma(
        collection_name=VECTOR_COLLECTION,
        embedding_function=embeddings or get_embeddings(),
        persist_directory=str(VECTOR_STORE_DIR),
    )


def index_exists() -> bool:
    """True when an index directory is present on disk.

    Checked before loading the embedding model, so a missing index costs
    nothing — the policy tool falls back to keyword search instead.
    """
    return VECTOR_STORE_DIR.exists() and any(VECTOR_STORE_DIR.iterdir())


def document_count(embeddings: Embeddings | None = None) -> int:
    """How many articles are indexed. 0 when the index is absent or empty."""
    if not index_exists():
        return 0
    try:
        store = get_vector_store(embeddings)
        return len(store.get(include=[])["ids"])
    except Exception:  # pragma: no cover - corrupt or unreadable index
        logger.exception("vector_store_unreadable")
        return 0
