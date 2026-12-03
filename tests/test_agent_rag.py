"""RAG tests: ingestion, the vector index, hybrid retrieval, and the fallback.

A real embedding model takes ~30s to load and a few hundred MB of RAM, so most
tests here use a cheap deterministic stand-in. The handful that need the real
model are marked `slow` and skipped unless the index has already been built.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest
from langchain_core.embeddings import Embeddings

from app.agent.rag import ingest as ingest_module
from app.agent.rag.ingest import content_hash, document_text, ingest, metadata_for
from app.agent.tools.policy import (
    _fuse,
    _lexical_rank,
    load_articles,
    search_articles,
)

KB_EVAL = Path(__file__).resolve().parents[1] / "_KB" / "_eval" / "evaluation-cases.md"


class HashEmbeddings(Embeddings):
    """Deterministic fake embeddings — no model, no download, no network.

    Vectors are derived from character counts, so semantically unrelated texts
    land far apart and identical texts land on the same point. Enough to test
    the plumbing: ingestion, idempotency, metadata, filtering.
    """

    dimensions = 16

    def _vector(self, text: str) -> list[float]:
        buckets = [0.0] * self.dimensions
        for index, char in enumerate(text.lower()):
            buckets[(ord(char) + index) % self.dimensions] += 1.0
        norm = sum(v * v for v in buckets) ** 0.5 or 1.0
        return [v / norm for v in buckets]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)


@pytest.fixture
def temp_index(monkeypatch, tmp_path):
    """Point the vector store at a throwaway directory."""
    from app.agent.rag import store as store_module

    index_dir = tmp_path / "chroma"
    monkeypatch.setattr(store_module, "VECTOR_STORE_DIR", index_dir)
    monkeypatch.setattr("app.agent.config.VECTOR_STORE_DIR", index_dir, raising=False)
    return index_dir


@pytest.fixture
def fake_index(temp_index):
    """A built index, using the deterministic stand-in embeddings."""
    embeddings = HashEmbeddings()
    report = ingest(embeddings=embeddings)
    return embeddings, report


# ------------------------------- the document -------------------------------

def test_embedded_document_fits_the_models_input_window():
    """The model truncates at 256 tokens; text past that is invisible, not free.

    This is the bug that made vector recall worse than keyword search: every
    article exceeded the window, so over half of each was silently dropped.
    """
    for article in load_articles():
        text = document_text(article)
        # ~3.8 chars/token, with headroom. Measured: median 105, max 171 tokens.
        assert len(text) / 3.8 < 240, f"{article.policy_id} is too long to embed"


def test_embedded_document_leads_with_title_and_tags():
    """Tags were written to describe the question a customer would ask, so they
    are closer to a real query than the body's formal prose."""
    article = next(a for a in load_articles() if a.tags)
    text = document_text(article)
    assert text.startswith(article.title)
    assert article.tags[0] in text


def test_content_hash_changes_with_content():
    articles = load_articles()
    first, second = articles[0], articles[1]
    assert content_hash(first) == content_hash(first)
    assert content_hash(first) != content_hash(second)


def test_metadata_is_flat_scalars_only():
    """Chroma rejects nested values, so tags must already be joined."""
    for article in load_articles():
        for key, value in metadata_for(article).items():
            assert isinstance(value, (str, int, float, bool)), f"{key} is {type(value)}"


def test_metadata_carries_the_citation_fields():
    meta = metadata_for(load_articles()[0])
    assert meta["policy_id"]
    assert meta["file_path"].startswith("_KB/")
    assert meta["content_hash"]


# -------------------------------- ingestion ---------------------------------

def test_ingest_indexes_every_article(fake_index):
    _, report = fake_index
    assert report.added == len(load_articles())
    assert report.updated == 0
    assert report.removed == 0
    assert report.total == len(load_articles())


def test_reingest_is_idempotent(fake_index):
    """Safe to run from a Makefile or a container entrypoint."""
    embeddings, _ = fake_index
    second = ingest(embeddings=embeddings)
    assert second.added == 0
    assert second.updated == 0
    assert second.removed == 0
    assert second.unchanged == len(load_articles())
    assert second.changed is False


def test_force_reingests_everything(fake_index):
    embeddings, _ = fake_index
    forced = ingest(force=True, embeddings=embeddings)
    assert forced.updated == len(load_articles())
    assert forced.added == 0


def test_a_changed_article_is_re_embedded(fake_index, monkeypatch):
    """Editing one KB article must update only that article."""
    embeddings, _ = fake_index
    articles = load_articles()
    edited = articles[0].__class__(
        policy_id=articles[0].policy_id,
        title=articles[0].title + " (revised)",
        category=articles[0].category,
        tags=articles[0].tags,
        file_path=articles[0].file_path,
        body=articles[0].body + "\n\nNew rule added.",
    )
    monkeypatch.setattr(
        ingest_module, "load_articles", lambda: (edited, *articles[1:])
    )

    report = ingest(embeddings=embeddings)
    assert report.updated == 1
    assert report.added == 0
    assert report.unchanged == len(articles) - 1


def test_a_deleted_article_leaves_the_index(fake_index, monkeypatch):
    """Otherwise the agent keeps citing a policy that no longer exists."""
    embeddings, _ = fake_index
    articles = load_articles()
    monkeypatch.setattr(ingest_module, "load_articles", lambda: articles[1:])

    report = ingest(embeddings=embeddings)
    assert report.removed == 1

    from app.agent.rag.store import get_vector_store

    remaining = get_vector_store(embeddings).get(include=[])["ids"]
    assert articles[0].policy_id not in remaining


def test_policy_id_is_the_document_id(fake_index):
    """So re-ingesting replaces an article instead of duplicating it."""
    embeddings, _ = fake_index
    from app.agent.rag.store import get_vector_store

    ids = set(get_vector_store(embeddings).get(include=[])["ids"])
    assert ids == {a.policy_id for a in load_articles()}


def test_document_count_reflects_the_index(fake_index):
    from app.agent.rag.store import document_count

    embeddings, _ = fake_index
    assert document_count(embeddings) == len(load_articles())


# ------------------------------- the fallback -------------------------------

def test_no_index_means_lexical_only_not_an_error(temp_index):
    """The agent must stay fully functional with no index and no model."""
    from app.agent.rag.store import index_exists

    assert index_exists() is False
    results = search_articles("delivered 31 days ago, wants a refund")
    assert results, "retrieval must still work without a vector index"
    assert any(r["policy_id"] == "REF-006" for r in results)


def test_vector_failure_degrades_instead_of_raising(monkeypatch):
    """A corrupt or unreadable index must not fail the customer's turn."""
    import app.agent.tools.policy as policy_module

    def explode(*_args, **_kwargs):
        raise RuntimeError("index is corrupt")

    monkeypatch.setattr(policy_module, "_vector_rank", lambda *a, **k: [])
    results = search_articles("refund window")
    assert results

    # And the real guard: _vector_rank itself swallows store failures.
    monkeypatch.undo()
    monkeypatch.setattr("app.agent.rag.store.index_exists", explode)
    assert policy_module._vector_rank("refund window", None, 5) == []


# ------------------------------ hybrid fusion -------------------------------

def test_fusion_rewards_agreement_between_retrievers():
    lexical = ["A", "B", "C"]
    vector = ["C", "B", "Z"]
    fused = _fuse(lexical, vector)
    # B is 2nd in both; C is 3rd and 1st. Both outrank the singletons.
    assert set(fused[:2]) == {"B", "C"}
    assert fused.index("A") > 1
    assert fused.index("Z") > 1


def test_fusion_keeps_items_unique():
    assert _fuse(["A", "B"], ["B", "A"]) in (["A", "B"], ["B", "A"])
    assert len(_fuse(["A", "B"], ["B", "A"])) == 2


def test_fusion_handles_an_empty_ranking():
    assert _fuse(["A", "B"], []) == ["A", "B"]
    assert _fuse([], []) == []


def test_lexical_rank_ignores_stopword_only_queries():
    assert _lexical_rank("the and of", load_articles(), 4) == []


def test_search_returns_nothing_for_a_blank_query():
    assert search_articles("   ") == []


def test_stopword_only_query_returns_nothing():
    """Vector similarity always ranks *something*, so without a guard a
    nonsense query would come back with confident-looking policy."""
    assert search_articles("the and of") == []
    assert search_articles("a an the") == []



def test_category_filter_is_honoured():
    hits = search_articles("refund window", category="refunds")
    assert hits
    assert all(h["category"] == "refunds" for h in hits)


def test_unknown_category_does_not_silently_return_nothing():
    hits = search_articles("refund window", category="not-a-real-category")
    assert hits, "a bad filter must not starve the agent of policy"


def test_results_carry_everything_needed_to_cite():
    for hit in search_articles("damaged on arrival"):
        assert hit["policy_id"]
        assert hit["title"]
        assert hit["excerpt"]
        assert hit["file_path"].startswith("_KB/")


# --------------------- retrieval quality (real model) -----------------------
# These need the built index; skipped when it is absent so a fresh clone can
# run the suite before `python -m app.agent.rag.ingest`.

def _real_index_available() -> bool:
    from app.agent.rag.store import index_exists

    return index_exists()


real_index = pytest.mark.skipif(
    not _real_index_available(),
    reason="vector index not built — run: python -m app.agent.rag.ingest",
)


def _eval_cases() -> list[tuple[str, list[str]]]:
    """Scenario → governing policy ids, from the project's own eval file."""
    raw = KB_EVAL.read_text(encoding="utf-8")
    cases: list[tuple[str, list[str]]] = []
    pattern = re.compile(
        r"^\s*\d+\.\s+\*\*(.+?)\*\*(.*?)(?=^\s*\d+\.\s+\*\*|\Z)", re.M | re.S
    )
    for match in pattern.finditer(raw):
        ids = re.findall(r"`([A-Z]+-\d+)`", match.group(2))
        if ids:
            cases.append((re.sub(r"\s+", " ", match.group(1)).strip(), ids))
    return cases


def test_eval_cases_are_parseable():
    cases = _eval_cases()
    assert len(cases) >= 20, f"only parsed {len(cases)} cases"


@real_index
def test_retrieval_recall_against_the_project_eval_cases():
    """The acceptance bar for retrieval.

    Measured at 20/24 on these cases with k=6 at the time of writing. The floor
    is set a little below that so a KB edit or a reworded article does not fail
    the build, while a real regression still does.
    """
    cases = _eval_cases()
    hits = sum(
        any(pid in [h["policy_id"] for h in search_articles(scenario)] for pid in ids)
        for scenario, ids in cases
    )
    assert hits >= len(cases) * 0.75, f"recall fell to {hits}/{len(cases)}"


@real_index
@pytest.mark.parametrize("query,expected", [
    ("delivered 31 days ago, wants a refund, item works fine", "REF-006"),
    ("cracked lamp arrived damaged, photos provided", "DMG-001"),
    ("second refund requested on an already-refunded order", "REF-003"),
    ("third contact about the same unresolved issue", "ESC-005"),
    ("final sale jacket, change of mind", "RET-002"),
])
def test_known_scenarios_retrieve_their_governing_policy(query, expected):
    found = [h["policy_id"] for h in search_articles(query)]
    assert expected in found, f"{query!r} returned {found}"


@real_index
@pytest.mark.parametrize("query,expected", [
    ("I changed my mind, can I send it back", "RET-001"),
    ("the box turned up empty", "DMG-003"),
])
def test_paraphrases_are_found_by_the_vector_half(query, expected):
    """These share little vocabulary with the article, so lexical alone misses
    them — this is what the embedding model buys."""
    found = [h["policy_id"] for h in search_articles(query)]
    assert expected in found, f"{query!r} returned {found}"


@real_index
def test_a_query_matching_nothing_returns_nothing():
    """Has content words, but nothing in the KB is about them. The distance
    floor is what stops arbitrary articles coming back."""
    assert search_articles("xylophone quantum banana") == []


@real_index
def test_the_distance_floor_does_not_reject_genuine_queries():
    """The floor sits in a measured gap: real queries 0.73-1.31, noise 1.75+."""
    from app.agent.config import RETRIEVAL_MAX_DISTANCE
    from app.agent.rag.store import get_vector_store

    store = get_vector_store()
    for query in (
        "delivered 31 days ago wants a refund",
        "cracked lamp arrived damaged",
        "third contact about the same issue",
    ):
        best = min(score for _doc, score in store.similarity_search_with_score(query, k=3))
        assert best <= RETRIEVAL_MAX_DISTANCE, f"{query!r} scored {best}"
