"""Policy retrieval over `_KB`: ingestion pipeline and vector store.

    store.py    the embedding model and the persisted Chroma index
    ingest.py   one-off, re-runnable pipeline that builds the index

Run the pipeline after cloning, and again whenever a `_KB` article changes:

    python -m app.agent.rag.ingest
"""
