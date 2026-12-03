"""Agent tool tests — run against the real Tool APIs, in process.

No LLM and no network: the tools talk to the FastAPI app through httpx's ASGI
transport, against the same per-test database copy every other test uses. So
these assert what the agent would actually observe.
"""
from __future__ import annotations

import httpx
import pytest

from app.agent.tools import ESCALATION_TOOLS, WRITE_TOOLS, build_tools
from app.agent.tools.client import ToolAPIClient
from tests.conftest import order_id_for

CUSTOMER = 1
OTHER_CUSTOMER = 2


@pytest.fixture
async def tools(client):
    """The inventory, wired to the test app and scoped to CUSTOMER."""
    from app.main import app

    api = ToolAPIClient(
        CUSTOMER,
        base_url="http://test",
        transport=httpx.ASGITransport(app=app),
    )
    try:
        yield {t.name: t for t in build_tools(api)}
    finally:
        await api.aclose()


@pytest.fixture
async def other_tools(client):
    """The same inventory scoped to a *different* customer."""
    from app.main import app

    api = ToolAPIClient(
        OTHER_CUSTOMER,
        base_url="http://test",
        transport=httpx.ASGITransport(app=app),
    )
    try:
        yield {t.name: t for t in build_tools(api)}
    finally:
        await api.aclose()


# ------------------------------- inventory ----------------------------------

@pytest.mark.asyncio
async def test_inventory_is_thirteen_tools(tools):
    assert len(tools) == 13, sorted(tools)


@pytest.mark.asyncio
async def test_no_tool_exposes_customer_id(tools):
    """The model must have no way to ask about another customer.

    Scope is injected into the client, never a tool parameter — this is the
    property the whole security argument rests on.
    """
    for name, tool in tools.items():
        assert "customer_id" not in tool.args, f"{name} exposes customer_id"


@pytest.mark.asyncio
async def test_every_tool_description_says_when_not_to_use_it(tools):
    """Selection accuracy comes from this text, not from the tool count."""
    for name, tool in tools.items():
        description = (tool.description or "").lower()
        assert "use when" in description, f"{name} has no 'use when' guidance"
        assert "do not use when" in description, f"{name} has no 'do not use when'"


@pytest.mark.asyncio
async def test_write_and_escalation_sets_match_the_inventory(tools):
    assert WRITE_TOOLS <= set(tools)
    assert ESCALATION_TOOLS <= WRITE_TOOLS


# --------------------------------- reads ------------------------------------

@pytest.mark.asyncio
async def test_find_customer_orders_lists_orders(tools):
    result = await tools["find_customer_orders"].ainvoke({})
    assert result["ok"] is True
    assert result["data"]["orders"], "the seeded customer should have orders"
    assert "order_id" in result["data"]["orders"][0]


@pytest.mark.asyncio
async def test_find_customer_orders_matches_an_order_number(tools):
    """Closes gap G1: customers quote order numbers, the API keys on order_id."""
    result = await tools["find_customer_orders"].ainvoke(
        {"order_number": "ORD-100001"}
    )
    assert result["ok"] is True
    assert result["data"]["matched"] == 1
    assert result["data"]["orders"][0]["order_number"] == "ORD-100001"


@pytest.mark.asyncio
async def test_order_number_match_is_case_insensitive(tools):
    result = await tools["find_customer_orders"].ainvoke(
        {"order_number": "  ord-100001  "}
    )
    assert result["data"]["matched"] == 1


@pytest.mark.asyncio
async def test_unknown_order_number_returns_a_do_not_guess_note(tools):
    """An empty result must steer the model, not leave it to invent an answer."""
    result = await tools["find_customer_orders"].ainvoke(
        {"order_number": "ORD-999999"}
    )
    assert result["ok"] is True
    assert result["data"]["orders"] == []
    assert "do not guess" in result["note"].lower()


@pytest.mark.asyncio
async def test_find_customer_orders_cannot_see_another_customers_order(other_tools):
    """ORD-100001 belongs to customer 1, so customer 2 must not find it."""
    result = await other_tools["find_customer_orders"].ainvoke(
        {"order_number": "ORD-100001"}
    )
    assert result["data"]["orders"] == []


@pytest.mark.asyncio
async def test_get_order_aggregates_three_endpoints(tools, client):
    """One call, so a WISMO answer costs one tool call instead of three."""
    oid = await order_id_for(client, CUSTOMER, "ORD-100001")
    result = await tools["get_order"].ainvoke({"order_id": oid})

    assert result["ok"] is True
    assert set(result["data"]) == {"order", "tracking", "delivery_estimate"}
    assert result["data"]["order"]["order_id"] == oid
    assert result["data"]["order"]["items"], "line items ride along, no extra call"


@pytest.mark.asyncio
async def test_get_order_rejects_another_customers_order(other_tools, client):
    """Scope is enforced by the API, whatever the model asks for."""
    oid = await order_id_for(client, CUSTOMER, "ORD-100001")
    result = await other_tools["get_order"].ainvoke({"order_id": oid})

    assert result["ok"] is False
    assert result["error"]["code"] == "ownership_violation"


@pytest.mark.asyncio
async def test_get_resolution_options_returns_every_lever(tools, client):
    oid = await order_id_for(client, CUSTOMER, "ORD-100001")
    result = await tools["get_resolution_options"].ainvoke({"order_id": oid})

    assert result["ok"] is True
    assert set(result["data"]) == {"refund", "return", "cancellation"}
    assert result["data"]["refund"]["refund_verdict"] == "eligible_agent_can_approve"


@pytest.mark.asyncio
async def test_get_order_resolutions_returns_all_three_record_kinds(tools, client):
    oid = await order_id_for(client, CUSTOMER, "ORD-100001")
    result = await tools["get_order_resolutions"].ainvoke({"order_id": oid})
    assert result["ok"] is True
    assert set(result["data"]) == {"refunds", "returns", "claims"}


@pytest.mark.asyncio
async def test_get_customer_context_aggregates_profile_and_credit(tools):
    result = await tools["get_customer_context"].ainvoke({})
    assert result["ok"] is True
    assert set(result["data"]) == {"profile", "addresses", "store_credit"}
    assert result["data"]["profile"]["customer_id"] == CUSTOMER


@pytest.mark.asyncio
async def test_missing_order_is_an_observation_not_an_exception(tools):
    """GUARD-001: the model must see a failure so it can escalate."""
    result = await tools["get_order"].ainvoke({"order_id": 99_999_999})
    assert result["ok"] is False
    assert result["error"]["code"] == "not_found"


# --------------------------------- writes -----------------------------------

@pytest.mark.asyncio
async def test_refund_without_confirmation_is_refused_before_the_api(tools, client):
    """The agent's own intent is not consent. Checked client-side too, so an
    unconfirmed refund never even reaches the API."""
    oid = await order_id_for(client, CUSTOMER, "ORD-100001")
    result = await tools["create_refund"].ainvoke(
        {"order_id": oid, "reason": "change of mind", "customer_confirmed": False}
    )
    assert result["ok"] is False
    assert result["error"]["code"] == "confirmation_required"

    # And nothing was created.
    records = await tools["get_order_resolutions"].ainvoke({"order_id": oid})
    assert records["data"]["refunds"] == [] or not records["data"]["refunds"]


@pytest.mark.asyncio
async def test_confirmed_refund_succeeds_within_policy(tools, client):
    oid = await order_id_for(client, CUSTOMER, "ORD-100001")
    result = await tools["create_refund"].ainvoke(
        {"order_id": oid, "reason": "change of mind", "customer_confirmed": True}
    )
    assert result["ok"] is True, result


@pytest.mark.asyncio
async def test_second_refund_is_blocked_by_policy(tools, client):
    """One refund per order — enforced by the API, not by the agent."""
    oid = await order_id_for(client, CUSTOMER, "ORD-100001")
    first = await tools["create_refund"].ainvoke(
        {"order_id": oid, "reason": "change of mind", "customer_confirmed": True}
    )
    assert first["ok"] is True

    second = await tools["create_refund"].ainvoke(
        {"order_id": oid, "reason": "again", "customer_confirmed": True}
    )
    assert second["ok"] is False
    # The API names the specific rule, which is exactly what the model needs to
    # explain the refusal rather than retry it.
    assert second["error"]["code"] == "refund_blocked_prior_refund"


@pytest.mark.asyncio
async def test_cancel_without_confirmation_is_refused(tools, client):
    # Any order will do: the confirmation guard short-circuits before the API.
    oid = await order_id_for(client, CUSTOMER, "ORD-100001")
    result = await tools["cancel_order"].ainvoke(
        {"order_id": oid, "reason": "no longer needed", "customer_confirmed": False}
    )
    assert result["ok"] is False
    assert result["error"]["code"] == "confirmation_required"


@pytest.mark.asyncio
async def test_return_without_confirmation_is_refused(tools, client):
    """The API does not check this for returns (gap G2), so the tool does."""
    oid = await order_id_for(client, CUSTOMER, "ORD-100001")
    result = await tools["create_return"].ainvoke(
        {
            "order_id": oid,
            "reason": "change_of_mind",
            "order_item_ids": [1],
            "customer_confirmed": False,
        }
    )
    assert result["ok"] is False
    assert result["error"]["code"] == "confirmation_required"


@pytest.mark.asyncio
async def test_create_ticket_escalates(tools):
    result = await tools["create_ticket"].ainvoke(
        {
            "subject": "Refund over the agent limit",
            "message": "Order value is $140; customer wants a refund within window.",
            "category": "refunds",
            "priority": "high",
        }
    )
    assert result["ok"] is True
    assert result["data"]["ticket_number"]


@pytest.mark.asyncio
async def test_created_ticket_can_be_read_back(tools):
    created = await tools["create_ticket"].ainvoke(
        {"subject": "Delay question", "message": "Order is late.", "category": "delays"}
    )
    number = created["data"]["ticket_number"]
    fetched = await tools["get_ticket"].ainvoke({"ticket_number": number})
    assert fetched["ok"] is True
    assert fetched["data"]["ticket_number"] == number


@pytest.mark.asyncio
async def test_unreachable_api_is_an_observation(client):
    """A network failure must not raise into the loop."""
    api = ToolAPIClient(CUSTOMER, base_url="http://127.0.0.1:9", timeout=0.3)
    try:
        tool = {t.name: t for t in build_tools(api)}["get_customer_context"]
        result = await tool.ainvoke({})
    finally:
        await api.aclose()

    assert result["ok"] is False
    assert result["error"]["code"] == "api_unreachable"
    assert "escalate" in result["error"]["message"].lower()
