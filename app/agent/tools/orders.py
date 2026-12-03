"""Read tools: finding orders and reading their state.

Each tool aggregates 1–3 Tool API endpoints into the one answer the agent
actually needs, so a WISMO question costs one tool call instead of three. The
descriptions carry explicit "use when / do not use when" guidance — that text,
not the number of tools, is what determines whether the model picks correctly.
"""
from __future__ import annotations

import asyncio
from typing import Any

from langchain_core.tools import BaseTool, tool

from app.agent.tools.client import ToolAPIClient


def order_tools(client: ToolAPIClient) -> list[BaseTool]:
    """Build the read tools, bound to one customer's scoped client."""

    @tool
    async def find_customer_orders(
        order_number: str | None = None,
        status: str | None = None,
        limit: int = 10,
    ) -> dict[str, Any]:
        """Find this customer's orders, optionally matching an order number.

        Use when: you need to know which order the customer means, or they
        quoted an order number like "ORD-100001". Nearly every conversation
        starts here, because every other order tool needs an `order_id` and the
        customer only ever knows the order *number*.

        Do not use when: you already have the `order_id` — call get_order
        instead, which returns far more detail.

        Returns a list of order summaries, each with the `order_id` the other
        tools take. If `order_number` is given, only exact matches are
        returned (case-insensitive).
        """
        result = await client.get(
            f"/customers/{client.customer_id}/orders",
            params={"limit": max(limit, 1), **({"status": status} if status else {})},
        )
        if not result["ok"]:
            return result

        items = (result["data"] or {}).get("items", [])
        if order_number:
            wanted = order_number.strip().casefold()
            items = [o for o in items if str(o.get("order_number", "")).casefold() == wanted]
            if not items:
                return {
                    "ok": True,
                    "data": {"orders": [], "matched": 0},
                    "note": (
                        f"No order numbered '{order_number}' on this account. Do not "
                        f"guess — ask the customer to re-check the number, or list "
                        f"their recent orders."
                    ),
                }
        return {"ok": True, "data": {"orders": items, "matched": len(items)}}

    @tool
    async def get_customer_context() -> dict[str, Any]:
        """Read this customer's profile, saved addresses and store-credit balance.

        Use when: the customer asks about their account, their store credit, or
        an address on file; or you need their loyalty tier to apply a policy.

        Do not use when: the question is about one order — that information is
        on get_order. This tool knows nothing about orders.

        There is no address-write API, so an address change can only be
        confirmed here and then escalated.
        """
        profile, addresses, credit = await asyncio.gather(
            client.get(f"/customers/{client.customer_id}"),
            client.get(f"/customers/{client.customer_id}/addresses"),
            client.get(f"/customers/{client.customer_id}/store-credit"),
        )
        if not profile["ok"]:
            return profile
        return {
            "ok": True,
            "data": {
                "profile": profile["data"],
                "addresses": addresses["data"] if addresses["ok"] else None,
                "store_credit": credit["data"] if credit["ok"] else None,
            },
        }

    @tool
    async def get_order(order_id: int) -> dict[str, Any]:
        """Read one order in full: details, line items, shipment tracking and
        delivery estimate.

        Use when: answering anything factual about a specific order — where is
        it, what is in it, what did it cost, is it late, has it been delivered.
        This is the single most useful read; prefer it over several narrower
        calls.

        Do not use when: you do not have an `order_id` yet — call
        find_customer_orders first. For whether a refund or return is *allowed*,
        call get_resolution_options; this tool reports facts, not verdicts.

        `delivery_estimate.days_late` is what the delay-compensation tiers are
        based on.
        """
        detail, tracking, estimate = await asyncio.gather(
            client.get(f"/orders/{order_id}"),
            client.get(f"/orders/{order_id}/tracking"),
            client.get(f"/orders/{order_id}/delivery-estimate"),
        )
        if not detail["ok"]:
            return detail
        return {
            "ok": True,
            "data": {
                "order": detail["data"],
                "tracking": tracking["data"] if tracking["ok"] else None,
                "delivery_estimate": estimate["data"] if estimate["ok"] else None,
            },
        }

    @tool
    async def get_resolution_options(order_id: int) -> dict[str, Any]:
        """Check which resolutions this order actually qualifies for: refund,
        return, cancellation and delay credit, each with the governing policy.

        Use when: the customer is unhappy and you are about to offer them
        something. Call this *before* mentioning any remedy, so you offer what
        is genuinely available rather than the first thing that comes to mind.

        Do not use when: you only need facts about the order (get_order), or you
        have already decided and the customer has confirmed — then call the
        matching write tool.

        This is read-only: it decides nothing and changes nothing. Returns a
        verdict per lever, so you can see every option at once.
        """
        refund, ret, cancel = await asyncio.gather(
            client.get(f"/orders/{order_id}/refund-eligibility"),
            client.get(f"/orders/{order_id}/return-eligibility"),
            client.get(f"/orders/{order_id}/cancellation-eligibility"),
        )
        if not any(r["ok"] for r in (refund, ret, cancel)):
            return refund
        return {
            "ok": True,
            "data": {
                "refund": refund["data"] if refund["ok"] else None,
                "return": ret["data"] if ret["ok"] else None,
                "cancellation": cancel["data"] if cancel["ok"] else None,
            },
        }

    @tool
    async def get_order_resolutions(order_id: int) -> dict[str, Any]:
        """List refunds, returns and claims that already exist on this order.

        Use when: the customer is chasing something already in progress —
        "where is my refund", "has my return been received", "what happened to
        my claim". Also use it to check whether a refund has already been issued
        before offering another.

        Do not use when: you are deciding whether a *new* resolution is allowed
        — that is get_resolution_options.

        The customer will not know whether their request became a refund, a
        return or a claim, so this returns all three.
        """
        refunds, returns, claims = await asyncio.gather(
            client.get(f"/orders/{order_id}/refunds"),
            client.get(f"/orders/{order_id}/returns"),
            client.get(f"/orders/{order_id}/claims"),
        )
        if not any(r["ok"] for r in (refunds, returns, claims)):
            return refunds
        return {
            "ok": True,
            "data": {
                "refunds": refunds["data"] if refunds["ok"] else None,
                "returns": returns["data"] if returns["ok"] else None,
                "claims": claims["data"] if claims["ok"] else None,
            },
        }

    return [
        find_customer_orders,
        get_customer_context,
        get_order,
        get_resolution_options,
        get_order_resolutions,
    ]
