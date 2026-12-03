"""Escalation tools: handing a conversation to a human, and chasing it after.

An agent with no way to escalate improvises instead, which is the failure mode
`_KB/agent-guardrails.md` is written to prevent. These two tools are the hatch.
"""
from __future__ import annotations

from typing import Any

from langchain_core.tools import BaseTool, tool

from app.agent.tools.client import ToolAPIClient


def support_tools(client: ToolAPIClient) -> list[BaseTool]:
    """Build the escalation tools, bound to one customer's scoped client."""

    @tool
    async def create_ticket(
        subject: str,
        message: str,
        category: str | None = None,
        order_number: str | None = None,
        priority: str = "normal",
    ) -> dict[str, Any]:
        """Escalate to a human specialist by opening a support ticket.

        Use when: the order value is over 100 USD and an action is needed; the
        customer wants an exception or override; there is abusive language or a
        legal or safety threat; this is a third contact about the same issue; a
        tool failure stops you verifying something; or you are out of scope.
        Escalating is always better than guessing or improvising a remedy.

        Do not use when: you can resolve it within policy yourself — opening a
        ticket then makes the customer wait for no reason.

        Write `message` for the colleague who picks this up: what the customer
        wants, what you checked, what you found, and what is blocking you.
        `category` is one of refunds, returns, shipping, delays, damaged,
        payments, account, warranty, promotions, order_management, other.
        `priority` is one of low, normal, high, urgent.

        Tell the customer the ticket number and when to expect a reply.
        """
        body: dict[str, Any] = {
            "subject": subject,
            "message": message,
            "priority": priority,
        }
        if category:
            body["category"] = category
        if order_number:
            body["order_number"] = order_number
        return await client.post("/tickets", body)

    @tool
    async def get_ticket(ticket_number: str) -> dict[str, Any]:
        """Read an existing support ticket and its message history.

        Use when: the customer is following up on a ticket they already have and
        quotes its number — you can tell them its status rather than opening a
        duplicate.

        Do not use when: you do not have a ticket number. Do not guess one.
        """
        return await client.get(f"/tickets/{ticket_number}")

    return [create_ticket, get_ticket]
