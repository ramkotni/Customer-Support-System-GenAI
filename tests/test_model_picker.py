"""The model-picker API: `GET /models`, and `model` on a question.

What these pin down is the contract the UI picker depends on — that every
catalogue model is listed with an honest availability flag, that the server's
default is only offered when it is usable, and that a model named on a message
reaches the harness instead of being silently ignored.

No provider is ever called: the responder is replaced with a recorder, so the
tests are offline and free.
"""
from __future__ import annotations

import json

import pytest

from app.agent import models
from tests.conftest import PUBLIC, as_customer

CUSTOMER = 1
BASE = "/api/v1/conversations"

pytestmark = pytest.mark.asyncio


@pytest.fixture
def anthropic_only(monkeypatch):
    """The situation this feature was built for: one provider's key is set.

    Keys are cleared from both sources (environment *and* settings), because
    `.env` is loaded into settings without being exported — see
    `ModelSpec.api_key`.
    """
    from app.core.config import settings

    for spec in models.CATALOG:
        monkeypatch.delenv(spec.api_key_env, raising=False)
        monkeypatch.setattr(settings, spec.api_key_env.lower(), "", raising=False)
    monkeypatch.setattr(settings, "anthropic_api_key", "test-key")
    monkeypatch.setattr(settings, "llm_model", "claude-sonnet-5-5")


@pytest.fixture
def no_keys(monkeypatch):
    from app.core.config import settings

    for spec in models.CATALOG:
        monkeypatch.delenv(spec.api_key_env, raising=False)
        monkeypatch.setattr(settings, spec.api_key_env.lower(), "", raising=False)


async def _create(client, customer_id: int = CUSTOMER) -> str:
    r = await client.post(BASE, headers=as_customer(customer_id), json={})
    assert r.status_code == 201, r.text
    return r.json()["id"]


# ------------------------------ GET /models --------------------------------

async def test_catalogue_lists_every_model_with_an_availability_flag(
    client, anthropic_only
):
    r = await client.get("/api/v1/models", headers=PUBLIC)
    assert r.status_code == 200, r.text
    body = r.json()

    by_id = {item["id"]: item for item in body["items"]}
    assert set(by_id) == {spec.id for spec in models.CATALOG}, (
        "the picker must see the whole catalogue, including models it cannot use"
    )
    assert by_id["claude-sonnet-5-5"]["available"] is True
    assert by_id["gpt-4o"]["available"] is False


async def test_an_unavailable_model_says_why(client, anthropic_only):
    r = await client.get("/api/v1/models", headers=PUBLIC)
    gpt = next(i for i in r.json()["items"] if i["id"] == "gpt-4o")
    assert gpt["unavailableReason"] == "OPENAI_API_KEY is not set", (
        "the picker shows this text, so it must name the missing key"
    )


async def test_an_available_model_has_no_reason(client, anthropic_only):
    r = await client.get("/api/v1/models", headers=PUBLIC)
    sonnet = next(i for i in r.json()["items"] if i["id"] == "claude-sonnet-5-5")
    assert sonnet["unavailableReason"] is None


async def test_catalogue_carries_the_label_and_context_window(client, anthropic_only):
    r = await client.get("/api/v1/models", headers=PUBLIC)
    sonnet = next(i for i in r.json()["items"] if i["id"] == "claude-sonnet-5-5")
    assert sonnet["label"] == "Claude Sonnet 5.5"
    assert sonnet["provider"] == "anthropic"
    assert sonnet["contextWindow"] > 0


async def test_default_is_offered_when_usable(client, anthropic_only):
    r = await client.get("/api/v1/models", headers=PUBLIC)
    body = r.json()
    assert body["default"] == "claude-sonnet-5-5"
    assert body["agentEnabled"] is True


async def test_default_is_null_when_it_is_not_usable(client, monkeypatch, anthropic_only):
    """Never preselect a model that cannot answer."""
    from app.core.config import settings

    monkeypatch.setattr(settings, "llm_model", "gpt-4o")  # no OpenAI key

    r = await client.get("/api/v1/models", headers=PUBLIC)
    body = r.json()
    assert body["default"] is None
    assert body["agentEnabled"] is True, "Claude models are still usable"


async def test_no_keys_disables_the_agent_but_still_lists_models(client, no_keys):
    r = await client.get("/api/v1/models", headers=PUBLIC)
    body = r.json()
    assert body["agentEnabled"] is False
    assert body["default"] is None
    assert body["items"], "the picker still shows what adding a key would unlock"
    assert all(item["available"] is False for item in body["items"])


async def test_catalogue_never_leaks_a_key(client, anthropic_only):
    r = await client.get("/api/v1/models", headers=PUBLIC)
    assert "test-key" not in r.text


async def test_catalogue_requires_an_api_key(client):
    r = await client.get("/api/v1/models")
    assert r.status_code == 401, r.text


async def test_catalogue_needs_no_customer_scope(client, anthropic_only):
    """It is not per-customer, so `X-Customer-Id` must not be required."""
    r = await client.get("/api/v1/models", headers=PUBLIC)
    assert r.status_code == 200, r.text


# -------------------------- model on a question -----------------------------

@pytest.fixture
def recorded_model(monkeypatch):
    """Capture the model ids that were asked for *by name*.

    The agent harness is replaced wholesale: what is under test is the routing
    of the choice, not the agent.

    Only explicit choices are recorded. Every request also builds a
    default-model responder through `get_chat_responder` (``model_id=None``),
    which is the behaviour these tests are not about — recording it would turn
    each assertion into a count of dependency resolutions.
    """
    seen: list[str] = []

    class RecordingResponder:
        def __init__(self, *, model_id=None, conversation_id=None, **_):
            if model_id is not None:
                seen.append(model_id)

        async def respond(self, *, question, history, customer_id):
            from app.services.chat_responder import ResponseChunk

            yield ResponseChunk(text="ok")

    import app.agent.responder as responder_module

    monkeypatch.setattr(responder_module, "AgentResponder", RecordingResponder)
    return seen


async def test_a_named_model_reaches_the_responder(client, anthropic_only, recorded_model):
    convo = await _create(client)
    r = await client.post(
        f"{BASE}/{convo}/messages",
        headers=as_customer(CUSTOMER),
        json={"content": "Where is my order?", "model": "claude-haiku-5-5"},
    )
    assert r.status_code == 201, r.text
    assert recorded_model == ["claude-haiku-5-5"]


async def test_a_named_model_reaches_the_responder_when_streaming(
    client, anthropic_only, recorded_model
):
    convo = await _create(client)
    r = await client.post(
        f"{BASE}/{convo}/messages/stream",
        headers=as_customer(CUSTOMER),
        json={"content": "Where is my order?", "model": "claude-opus-5-5"},
    )
    assert r.status_code == 200, r.text
    assert "event: done" in r.text
    assert recorded_model == ["claude-opus-5-5"]


async def test_omitting_the_model_uses_the_server_default(client, anthropic_only):
    """An older client that knows nothing about models keeps working."""
    convo = await _create(client)
    r = await client.post(
        f"{BASE}/{convo}/messages",
        headers=as_customer(CUSTOMER),
        json={"content": "Where is my order ORD-100001?"},
    )
    assert r.status_code == 201, r.text
    assert r.json()["ai"]["content"]


async def test_an_unknown_model_is_a_422_listing_the_valid_ids(client, anthropic_only):
    convo = await _create(client)
    r = await client.post(
        f"{BASE}/{convo}/messages",
        headers=as_customer(CUSTOMER),
        json={"content": "hi", "model": "gpt-9-ultra"},
    )
    assert r.status_code == 422, r.text
    error = r.json()["error"]
    assert error["code"] == "unknown_model"
    assert "claude-sonnet-5-5" in error["details"]["allowed"]


async def test_a_model_without_a_key_is_a_422_not_a_silent_fallback(
    client, anthropic_only
):
    """Picking GPT-4o with no OpenAI key must say so.

    The placeholder responder would otherwise answer, and its reply would look
    like the model's own — the one outcome a tester must never be shown.
    """
    convo = await _create(client)
    r = await client.post(
        f"{BASE}/{convo}/messages",
        headers=as_customer(CUSTOMER),
        json={"content": "hi", "model": "gpt-4o"},
    )
    assert r.status_code == 422, r.text
    assert r.json()["error"]["code"] == "model_unavailable"


async def test_a_rejected_model_leaves_no_turn_behind(client, anthropic_only):
    """The model is resolved before the turn is opened."""
    convo = await _create(client)
    await client.post(
        f"{BASE}/{convo}/messages",
        headers=as_customer(CUSTOMER),
        json={"content": "hi", "model": "gpt-4o"},
    )

    r = await client.get(f"{BASE}/{convo}", headers=as_customer(CUSTOMER))
    assert r.json()["turns"] == [], "a refused model must not half-write a turn"


async def test_a_rejected_model_fails_before_the_stream_opens(client, anthropic_only):
    """A 422 the client can read, not an SSE error frame mid-answer."""
    convo = await _create(client)
    r = await client.post(
        f"{BASE}/{convo}/messages/stream",
        headers=as_customer(CUSTOMER),
        json={"content": "hi", "model": "gpt-4o"},
    )
    assert r.status_code == 422, r.text
    assert "text/event-stream" not in r.headers.get("content-type", "")
    assert json.loads(r.text)["error"]["code"] == "model_unavailable"


async def test_the_model_can_change_between_turns(client, anthropic_only, recorded_model):
    """The choice is per message, so switching mid-conversation is allowed."""
    convo = await _create(client)
    for model_id in ("claude-haiku-5-5", "claude-opus-5-5"):
        r = await client.post(
            f"{BASE}/{convo}/messages",
            headers=as_customer(CUSTOMER),
            json={"content": "hi", "model": model_id},
        )
        assert r.status_code == 201, r.text

    assert recorded_model == ["claude-haiku-5-5", "claude-opus-5-5"]
