"""End-to-end: the responder, the real tool layer, a scripted model.

This is the Phase 2 contract under test — `respond()` must yield text chunks
then exactly one `meta` chunk, never leak reasoning, and let cancellation
through. The model is scripted; the tools hit the real API in process.
"""
from __future__ import annotations

import asyncio

import httpx
import pytest
from langchain_core.messages import AIMessage

from app.agent.responder import AgentResponder
from app.services.chat_responder import ContextMessage

CUSTOMER = 1


class ScriptedModel:
    def __init__(self, *responses: AIMessage) -> None:
        self._responses = list(responses)
        self.seen: list[list] = []

    def bind_tools(self, tools):
        return self

    async def ainvoke(self, messages, **_):
        self.seen.append(list(messages))
        if not self._responses:
            return AIMessage(content="done")
        return self._responses.pop(0)


def call(name: str, args: dict, cid: str = "c1") -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[{"name": name, "args": args, "id": cid, "type": "tool_call"}],
    )


@pytest.fixture
def responder(client, monkeypatch):
    """A responder whose tools reach the test app, with a scripted model."""
    from app.main import app
    from app.agent import models, responder as responder_module

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")

    def make(*responses: AIMessage) -> tuple[AgentResponder, ScriptedModel]:
        model = ScriptedModel(*responses)
        monkeypatch.setattr(models, "get_chat_model", lambda *a, **k: model)
        monkeypatch.setattr(responder_module.models, "get_chat_model",
                            lambda *a, **k: model)
        agent = AgentResponder(
            model_id="claude-sonnet-5-5",
            conversation_id="conv_test",
            base_url="http://test",
            http_transport=httpx.ASGITransport(app=app),
        )
        return agent, model

    return make


async def drain(agent, question, history=None):
    texts: list[str] = []
    metas = []
    async for chunk in agent.respond(
        question=question, history=history or [], customer_id=CUSTOMER
    ):
        if chunk.text:
            texts.append(chunk.text)
        if chunk.meta:
            metas.append(chunk.meta)
    return "".join(texts), metas


# ------------------------------- the contract --------------------------------

@pytest.mark.asyncio
async def test_yields_text_then_exactly_one_meta(responder):
    agent, _ = responder(AIMessage(content="Your order arrives Friday."))
    answer, metas = await drain(agent, "Where is my order?")

    assert answer == "Your order arrives Friday."
    assert len(metas) == 1, "exactly one meta chunk, at the end"
    assert metas[0].escalated is False


@pytest.mark.asyncio
async def test_a_real_tool_call_reaches_the_api_and_fills_meta(responder):
    """The agent looks the order up for real, then answers."""
    agent, model = responder(
        call("find_customer_orders", {"order_number": "ORD-100001"}),
        AIMessage(content="Order ORD-100001 is on its way."),
    )
    answer, metas = await drain(agent, "Where is ORD-100001?")

    assert "ORD-100001" in answer
    assert metas[0].tools == ["find_customer_orders"]

    # The observation the model saw came from the real API.
    from langchain_core.messages import ToolMessage

    observations = [m for m in model.seen[-1] if isinstance(m, ToolMessage)]
    assert observations
    assert '"matched": 1' in observations[0].content


@pytest.mark.asyncio
async def test_policy_retrieval_populates_citations(responder):
    agent, _ = responder(
        call("search_policy", {"query": "delivery delay compensation tiers"}),
        AIMessage(content="A 4-day delay qualifies for $5 in store credit."),
    )
    _, metas = await drain(agent, "My order is 4 days late")

    assert metas[0].tools == ["search_policy"]
    assert metas[0].citations, "the answer must cite the KB"
    assert any("delays-and-compensation" in c for c in metas[0].citations)


@pytest.mark.asyncio
async def test_escalation_sets_the_meta_flag(responder):
    agent, _ = responder(
        call("create_ticket", {"subject": "Over limit", "message": "Needs a human."}),
        AIMessage(content="I've raised a ticket for you."),
    )
    _, metas = await drain(agent, "I want to speak to someone")

    assert metas[0].escalated is True


@pytest.mark.asyncio
async def test_system_prompt_and_question_are_sent_to_the_model(responder):
    from langchain_core.messages import HumanMessage, SystemMessage

    agent, model = responder(AIMessage(content="ok"))
    await drain(agent, "Where is my order?")

    first_call = model.seen[0]
    assert isinstance(first_call[0], SystemMessage)
    assert "customer support assistant" in first_call[0].content
    assert isinstance(first_call[-1], HumanMessage)
    assert first_call[-1].content == "Where is my order?"


@pytest.mark.asyncio
async def test_prior_turns_are_passed_as_context(responder):
    """Phase 2 assembles history; the harness must actually use it."""
    from langchain_core.messages import AIMessage as AI, HumanMessage

    agent, model = responder(AIMessage(content="It is the desk lamp."))
    history = [
        ContextMessage(role="human", content="I have a problem", message_id="msg_1"),
        ContextMessage(role="ai", content="Which order?", message_id="msg_2"),
    ]
    await drain(agent, "The second one", history=history)

    sent = model.seen[0]
    human = [m.content for m in sent if isinstance(m, HumanMessage)]
    ai = [m.content for m in sent if isinstance(m, AI)]
    assert "I have a problem" in human
    assert "Which order?" in ai
    assert human[-1] == "The second one", "the new question comes last"


@pytest.mark.asyncio
async def test_unconfirmed_refund_is_refused_end_to_end(responder, client):
    """The safety property that matters most: no refund without consent."""
    from tests.conftest import order_id_for

    oid = await order_id_for(client, CUSTOMER, "ORD-100001")
    agent, _ = responder(
        call("create_refund", {"order_id": oid, "reason": "wants money back",
                               "customer_confirmed": False}),
        AIMessage(content="Shall I go ahead and refund that?"),
    )
    answer, _ = await drain(agent, "I want a refund")

    assert "Shall I" in answer

    # Verify against the API that nothing was actually refunded.
    from tests.conftest import as_customer

    records = await client.get(
        f"/api/v1/orders/{oid}/refunds", headers=as_customer(CUSTOMER)
    )
    assert records.status_code == 200
    assert records.json() == [], "no refund may exist without the customer's consent"


@pytest.mark.asyncio
async def test_cancellation_propagates_through_the_responder(responder):
    class Hanging:
        def bind_tools(self, tools):
            return self

        async def ainvoke(self, messages, **_):
            await asyncio.sleep(10)

    from app.agent import models, responder as responder_module

    agent, _ = responder(AIMessage(content="unused"))
    hanging = Hanging()
    for module in (models, responder_module.models):
        module.get_chat_model = lambda *a, **k: hanging  # type: ignore[assignment]

    async def run():
        async for _ in agent.respond(question="hi", history=[], customer_id=CUSTOMER):
            pass

    task = asyncio.create_task(run())
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


@pytest.mark.asyncio
async def test_a_run_is_written_to_the_decision_log(responder, monkeypatch, tmp_path):
    from app.agent.harness import decision_log

    log = tmp_path / "decision-log.md"
    monkeypatch.setattr(decision_log, "DECISION_LOG_PATH", log)

    agent, _ = responder(
        call("find_customer_orders", {"order_number": "ORD-100001"}),
        AIMessage(content="On its way."),
    )
    await drain(agent, "Where is ORD-100001?")

    assert log.exists()
    text = log.read_text()
    assert "Where is ORD-100001?" in text
    assert "`find_customer_orders`" in text
    assert "conv_test" in text
