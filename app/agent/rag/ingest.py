"""Ingestion pipeline: `_KB` Markdown → embedded, searchable policy index.

Run once after cloning, and again whenever a policy article changes:

    python -m app.agent.rag.ingest          # only what changed
    python -m app.agent.rag.ingest --force  # rebuild everything

**One chunk per article, and the chunk is condensed rather than split.**

Each article stays one indexed unit carrying one `policy_id`: splitting is the
usual largest source of wrong-policy answers, because it separates a rule from
its exceptions. But the embedding model has a **256-token input window**, and
every `_KB` article is longer than that (median 538 tokens) — so embedding the
full body silently truncated more than half of each article away, and retrieval
measurably suffered.

So what gets embedded is a condensed, query-shaped view of the article: title,
category, tags and the summary paragraph. That fits the window, and it is much
closer in shape to what a customer actually asks than the body's formal prose.
The full article is never stored here — display text is read from `_KB` at
query time, keyed by `policy_id`, so there is one source of truth for it.

**Idempotent.** Each article's content hash is stored alongside it, so a re-run
re-embeds only articles whose text actually changed, and drops articles deleted
from `_KB`. That makes the pipeline safe to run from a Makefile, a container
entrypoint, or by hand after a typo fix.
"""
from __future__ import annotations

import argparse
import hashlib
from dataclasses import dataclass

from langchain_core.embeddings import Embeddings

from app.agent.rag.store import get_vector_store
from app.agent.tools.policy import PolicyArticle, load_articles
from app.core.logging import configure_logging, get_logger

logger = get_logger("app.agent.rag.ingest")


@dataclass
class IngestReport:
    added: int = 0
    updated: int = 0
    unchanged: int = 0
    removed: int = 0

    @property
    def total(self) -> int:
        return self.added + self.updated + self.unchanged

    @property
    def changed(self) -> bool:
        return bool(self.added or self.updated or self.removed)

    def __str__(self) -> str:
        return (
            f"{self.total} articles indexed "
            f"({self.added} added, {self.updated} updated, "
            f"{self.unchanged} unchanged, {self.removed} removed)"
        )


def content_hash(article: PolicyArticle) -> str:
    """Fingerprint of everything that affects the embedding or the answer."""
    material = "\n".join(
        [article.title, article.category, " ".join(article.tags), article.body]
    )
    return hashlib.sha256(material.encode("utf-8")).hexdigest()[:16]


#: Characters of article text to embed alongside the metadata. Chosen to keep
#: the whole document inside the embedding model's 256-token window — roughly
#: 4 characters per token, less the title/category/tags prefix.
EMBED_BODY_CHARS = 700


def document_text(article: PolicyArticle) -> str:
    """What actually gets embedded: a condensed, query-shaped view.

    Title and tags come first because they were written to describe the
    question a customer would ask ("outside window", "past 30 days",
    "decline") — far closer to a real query than the body's formal prose. Then
    the summary paragraph, which states the rule in one or two sentences.

    Kept inside the model's 256-token window on purpose: anything beyond it is
    silently dropped, so text past the limit is not free, it is invisible.
    """
    tags = ", ".join(article.tags)
    return "\n".join(
        [
            article.title,
            article.category,
            tags,
            "",
            _gist(article)[:EMBED_BODY_CHARS],
        ]
    )


def _gist(article: PolicyArticle) -> str:
    """The article's summary paragraph, else its opening prose."""
    blocks = [b.strip() for b in article.body.split("\n\n") if b.strip()]
    for block in blocks:
        if block.startswith("**Summary."):
            return block
    return " ".join(blocks[:2]) if blocks else article.title


def metadata_for(article: PolicyArticle) -> dict:
    """Chroma metadata. Values must be flat scalars, so tags are joined."""
    return {
        "policy_id": article.policy_id,
        "title": article.title,
        "category": article.category,
        "file_path": article.file_path,
        "tags": ", ".join(article.tags),
        "content_hash": content_hash(article),
    }


def ingest(*, force: bool = False, embeddings: Embeddings | None = None) -> IngestReport:
    """Build or refresh the index. Returns what changed."""
    articles = load_articles()
    store = get_vector_store(embeddings)
    report = IngestReport()

    existing = store.get(include=["metadatas"])
    existing_hashes = {
        doc_id: (meta or {}).get("content_hash")
        for doc_id, meta in zip(existing["ids"], existing["metadatas"], strict=False)
    }

    stale: list[str] = []
    to_add: list[PolicyArticle] = []

    for article in articles:
        current = content_hash(article)
        if article.policy_id not in existing_hashes:
            to_add.append(article)
            report.added += 1
        elif force or existing_hashes[article.policy_id] != current:
            stale.append(article.policy_id)
            to_add.append(article)
            report.updated += 1
        else:
            report.unchanged += 1

    # Articles deleted from _KB must leave the index, or the agent keeps citing
    # a policy that no longer exists.
    live_ids = {a.policy_id for a in articles}
    orphaned = [doc_id for doc_id in existing_hashes if doc_id not in live_ids]
    report.removed = len(orphaned)

    if stale or orphaned:
        store.delete(ids=[*stale, *orphaned])

    if to_add:
        # `policy_id` is the document id, so re-ingesting an article replaces it
        # rather than duplicating it.
        store.add_texts(
            texts=[document_text(a) for a in to_add],
            metadatas=[metadata_for(a) for a in to_add],
            ids=[a.policy_id for a in to_add],
        )

    logger.info(
        "kb_ingest_complete",
        extra={
            "added": report.added,
            "updated": report.updated,
            "unchanged": report.unchanged,
            "removed": report.removed,
        },
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Embed the _KB policy articles into the local vector index."
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-embed every article, even unchanged ones.",
    )
    args = parser.parse_args()

    configure_logging()
    report = ingest(force=args.force)
    print(report)


if __name__ == "__main__":
    main()
