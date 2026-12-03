"""Policy retrieval over the `_KB` knowledge base.

The agent must never state a rule, window, limit or amount from memory —
`_KB/agent-guardrails.md` requires every resolution to be grounded in a policy
article and to cite its `policy_id`. This tool is how it reads them.

**Hybrid retrieval**: lexical term scoring and local vector similarity, fused
by reciprocal rank. Both are used because, measured against the policy ids the
eval cases name, each catches what the other misses:

* *Lexical* is unusually strong on this corpus — the `tags` were hand-written
  to describe the question a customer would ask ("outside window", "past 30
  days", "decline"), so term overlap is a real signal rather than a proxy.
* *Vector* handles the paraphrase case, where the customer and the article
  share meaning but no vocabulary.

Lexical alone scored 9/9 on the sample; vector alone 8/9, but missing a
different case. Fusing them is cheap and strictly safer than betting on either.

If the vector index has not been built (`python -m app.agent.rag.ingest`),
retrieval silently falls back to lexical only. The agent stays fully functional
with no index, no model download and no API key — it just loses the paraphrase
robustness.
"""
from __future__ import annotations

import asyncio
import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from langchain_core.tools import BaseTool, tool

from app.agent.config import RETRIEVAL_K, RETRIEVAL_MAX_DISTANCE
from app.core.config import settings
from app.core.logging import get_logger

logger = get_logger("app.agent.tools.policy")

# Words too common in a support KB to discriminate between articles.
_STOPWORDS = frozenset("""
a an and are as at be but by can do does for from has have how i if in into is
it its me my of on or our that the their them they this to was what when where
which who will with you your please need want get got
""".split())

_FRONTMATTER = re.compile(r"\A---\s*\n(.*?)\n---\s*\n", re.DOTALL)


@dataclass(frozen=True)
class PolicyArticle:
    policy_id: str
    title: str
    category: str
    tags: tuple[str, ...]
    file_path: str
    body: str

    @property
    def haystack(self) -> str:
        return f"{self.title}\n{' '.join(self.tags)}\n{self.body}".casefold()


def _parse_frontmatter(raw: str) -> tuple[dict[str, str], str]:
    """Minimal YAML-frontmatter reader — flat `key: value` pairs only.

    Deliberately not a YAML dependency: the only fields needed are scalars and
    one inline list, and every `_KB` article follows that shape.
    """
    match = _FRONTMATTER.match(raw)
    if not match:
        return {}, raw
    meta: dict[str, str] = {}
    for line in match.group(1).splitlines():
        if line.startswith((" ", "\t", "#")) or ":" not in line:
            continue
        key, _, value = line.partition(":")
        meta[key.strip()] = value.strip().strip('"').strip("'")
    return meta, raw[match.end():]


def _split_tags(value: str) -> tuple[str, ...]:
    return tuple(t.strip() for t in value.strip("[]").split(",") if t.strip())


@lru_cache(maxsize=1)
def load_articles() -> tuple[PolicyArticle, ...]:
    """Read and parse every `_KB` article once per process."""
    articles: list[PolicyArticle] = []
    kb_dir = settings.kb_dir
    for path in sorted(kb_dir.rglob("*.md")):
        raw = path.read_text(encoding="utf-8")
        meta, body = _parse_frontmatter(raw)
        policy_id = meta.get("policy_id")
        if not policy_id:
            continue  # not a policy article (e.g. a folder README)
        articles.append(
            PolicyArticle(
                policy_id=policy_id,
                title=meta.get("title", path.stem),
                category=meta.get("category", path.parent.name),
                tags=_split_tags(meta.get("tags", "")),
                file_path=str(path.relative_to(settings.project_root)),
                body=body.strip(),
            )
        )
    logger.info("kb_articles_loaded", extra={"count": len(articles)})
    return tuple(articles)


def _terms(query: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", query.casefold())
    return [w for w in words if len(w) > 2 and w not in _STOPWORDS]


def _score(article: PolicyArticle, terms: list[str]) -> float:
    """Weighted term overlap. Title and tags count for more than the body.

    A tag match is the strongest signal on this corpus: the tags were written
    to describe the question a customer would ask.
    """
    title = article.title.casefold()
    tags = " ".join(article.tags).casefold()
    body = article.body.casefold()

    total = 0.0
    for term in terms:
        if term in title:
            total += 6.0
        if term in tags:
            total += 4.0
        hits = body.count(term)
        if hits:
            # Diminishing returns: a term appearing 20 times is not 20x the
            # signal of appearing once.
            total += min(hits, 5) * 0.5
    return total


def _excerpt(article: PolicyArticle, limit: int = 900) -> str:
    """The article's summary paragraph if it has one, else its opening."""
    for block in article.body.split("\n\n"):
        clean = block.strip()
        if clean.startswith("**Summary."):
            return clean[:limit]
    text = re.sub(r"\n{2,}", "\n", article.body).strip()
    return text[:limit]


#: Reciprocal-rank-fusion constant. 60 is the standard choice; it damps the
#: influence of any single list's top rank so one retriever cannot dominate.
_RRF_K = 60


def _lexical_rank(query: str, candidates: tuple[PolicyArticle, ...], limit: int) -> list[str]:
    """Policy ids ordered by weighted term overlap, best first."""
    terms = _terms(query)
    if not terms:
        return []
    scored = [(_score(a, terms), a) for a in candidates]
    ranked = sorted(
        (pair for pair in scored if pair[0] > 0),
        key=lambda pair: (-pair[0], pair[1].policy_id),
    )
    return [a.policy_id for _, a in ranked[:limit]]


def _vector_rank(query: str, category: str | None, limit: int) -> list[str]:
    """Policy ids ordered by embedding similarity, best first.

    Returns an empty list — rather than raising — when the index has not been
    built or cannot be read, so retrieval degrades to lexical instead of
    failing the turn.
    """
    try:
        from app.agent.rag.store import index_exists

        if not index_exists():
            return []

        from app.agent.rag.store import get_vector_store

        store = get_vector_store()
        where = {"category": category} if category else None
        hits = store.similarity_search_with_score(query, k=limit, filter=where)
    except Exception:
        logger.exception("vector_search_failed")
        return []

    # Drop hits past the distance floor. Cosine similarity always returns a
    # nearest neighbour, so this is what stops a nonsense query producing
    # confident-looking policy.
    return [
        doc.metadata["policy_id"]
        for doc, distance in hits
        if doc.metadata.get("policy_id") and distance <= RETRIEVAL_MAX_DISTANCE
    ]


def _fuse(*rankings: list[str]) -> list[str]:
    """Reciprocal rank fusion of several ranked id lists."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, policy_id in enumerate(ranking):
            scores[policy_id] = scores.get(policy_id, 0.0) + 1.0 / (_RRF_K + rank + 1)
    return [pid for pid, _ in sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))]


def search_articles(
    query: str, category: str | None = None, k: int = RETRIEVAL_K
) -> list[dict[str, Any]]:
    """Rank `_KB` articles against a query. Pure function — easy to test.

    Hybrid: lexical and vector rankings are fused by reciprocal rank. Falls
    back to lexical alone when no vector index is present.
    """
    if not query.strip():
        return []

    # A query with no content words has nothing to search for, by either
    # method. Returning nothing is right: the tool then tells the agent to
    # rephrase or escalate rather than answer from memory.
    if not _terms(query):
        return []

    articles = load_articles()
    by_id = {a.policy_id: a for a in articles}

    candidates = articles
    if category:
        wanted = category.strip().casefold()
        filtered = tuple(a for a in candidates if a.category.casefold() == wanted)
        # An unknown or empty category must not silently return nothing.
        candidates = filtered or articles

    # Over-fetch from each retriever so fusion has something to work with.
    depth = max(k * 3, 10)
    lexical = _lexical_rank(query, candidates, depth)
    vector = [
        pid for pid in _vector_rank(query, category, depth)
        # Honour the category filter even if the index predates it.
        if pid in {a.policy_id for a in candidates}
    ]

    if vector:
        ordered = _fuse(lexical, vector)
    else:
        ordered = lexical

    return [_as_result(by_id[pid]) for pid in ordered[:k] if pid in by_id]


def _as_result(article: PolicyArticle) -> dict[str, Any]:
    """The shape the agent sees. Display text comes from `_KB`, not the index,
    so there is one source of truth for what an article says."""
    return {
        "policy_id": article.policy_id,
        "title": article.title,
        "category": article.category,
        "excerpt": _excerpt(article),
        "file_path": article.file_path,
    }


def policy_tools() -> list[BaseTool]:
    """Build the retrieval tool. Needs no customer scope — policy is public."""

    @tool
    async def search_policy(
        query: str, category: str | None = None, k: int = RETRIEVAL_K
    ) -> dict[str, Any]:
        """Look up the policy that governs a situation, in the knowledge base.

        Use when: you are about to state or apply any rule, time window,
        monetary limit, fee or eligibility condition. Call it before you commit
        to an answer — never state policy from memory, and never invent a
        policy id. Also use it when the customer asks "what is your policy on…".

        Do not use when: you need facts about a specific order (that is
        get_order) or whether this order qualifies (get_resolution_options).
        This tool knows the rules, not the customer.

        Phrase `query` as the customer's situation ("delivered 31 days ago,
        wants a refund") rather than a keyword. Optionally narrow with
        `category`: refunds, returns, shipping-and-delivery,
        delays-and-compensation, damaged-or-wrong-items, payments-and-billing,
        order-management, escalation, warranty, account-and-privacy,
        store-credit-and-promotions, product-specific-rules, contact-and-hours,
        legal.

        Returns up to `k` articles with their `policy_id`, which you must cite
        for every resolution.
        """
        # Embedding a query is CPU-bound and synchronous; run it off the event
        # loop so one policy lookup cannot stall other in-flight requests.
        results = await asyncio.to_thread(
            search_articles, query, category=category, k=k
        )
        if not results:
            return {
                "ok": True,
                "data": {"articles": []},
                "note": (
                    "No policy matched. Rephrase as the customer's situation, or "
                    "escalate rather than answering from memory."
                ),
            }
        return {"ok": True, "data": {"articles": results}}

    return [search_policy]
