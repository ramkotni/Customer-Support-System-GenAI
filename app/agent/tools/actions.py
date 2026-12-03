"""Write tools: the actions that actually resolve a ticket.

These stay one-per-action rather than collapsing into a polymorphic
``resolve_order(action=…)``. Each takes different arguments, has different
confirmation semantics and a different approval threshold, and writes a
different audit record; merging them would make it easier for the model to fire
the wrong irreversible action, which costs far more than the tokens saved.

**Confirmation is not the agent's to give.** ``customer_confirmed`` means the
customer said yes *in words, in this conversation*. The API enforces it on
refunds and cancellations, and every description below says plainly that the
model's own summary of what the customer wants is not consent. In practice this
makes a resolution span two turns: explain and ask, then act once they agree.
"""
from __future__ import annotations

from typing import Any

from langchain_core.tools import BaseTool, tool

from app.agent.tools.client import ToolAPIClient

_NOT_CONSENT = (
    "Set customer_confirmed=true only if the customer has said yes in words in "
    "this conversation. Asking about it, or your own reading of what they want, "
    "is not consent."
)


def action_tools(client: ToolAPIClient) -> list[BaseTool]:
    """Build the write tools, bound to one customer's scoped client."""

    @tool
    async def create_refund(
        order_id: int,
        reason: str,
        customer_confirmed: bool,
        method: str = "original_payment",
        amount_cents: int | None = None,
    ) -> dict[str, Any]:
        """Refund an order, in full or in part.

        Use when: get_resolution_options says a refund is eligible, the order
        value is 100 USD or less, and the customer has explicitly agreed.

        Do not use when: eligibility is unknown or negative; the order value is
        over 100 USD (collect the details and call create_ticket instead); a
        refund already exists on the order; or the customer has only asked about
        a refund without agreeing to one.

        `method` is one of original_payment, store_credit, gift_card. Omit
        `amount_cents` to refund the full order value. The API re-checks policy
        and will refuse if the rules do not allow it — do not try to work around
        a refusal, explain it.
        """
        if not customer_confirmed:
            return {
                "ok": False,
                "error": {
                    "code": "confirmation_required",
                    "message": "Refund not attempted: the customer has not agreed yet. "
                               "Explain the refund and ask them to confirm first.",
                },
            }
        body: dict[str, Any] = {
            "reason": reason,
            "method": method,
            "customer_confirmed": True,
        }
        if amount_cents is not None:
            body["amount_cents"] = amount_cents
        return await client.post(f"/orders/{order_id}/refunds", body)

    @tool
    async def create_return(
        order_id: int,
        reason: str,
        order_item_ids: list[int],
        customer_confirmed: bool,
    ) -> dict[str, Any]:
        """Open a return (RMA) for specific items on an order.

        Use when: get_resolution_options says the items are returnable and the
        customer has agreed to send them back.

        Do not use when: the items are final sale or otherwise non-returnable;
        the item arrived damaged or wrong (use create_claim, which needs no
        return shipment); or the customer has not confirmed.

        `reason` must be one of: change_of_mind, wrong_size, defective, damaged,
        wrong_item, missing_item, not_as_described, other. `order_item_ids` come
        from get_order's line items — return only the items the customer named.
        """
        if not customer_confirmed:
            return {
                "ok": False,
                "error": {
                    "code": "confirmation_required",
                    "message": "Return not attempted: the customer has not agreed yet.",
                },
            }
        return await client.post(
            f"/orders/{order_id}/returns",
            {
                "reason": reason,
                "order_item_ids": order_item_ids,
                "customer_confirmed": True,
            },
        )

    @tool
    async def create_claim(
        order_id: int,
        type: str,
        description: str,
        order_item_id: int | None = None,
        photos_provided: bool = False,
    ) -> dict[str, Any]:
        """Open a claim for an item that arrived damaged, defective, wrong or missing.

        Use when: the customer reports a problem with what they received, rather
        than changing their mind. This is the right first step for "it arrived
        broken" or "you sent the wrong thing" — it needs no return shipment.

        Do not use when: the customer simply no longer wants the item (that is
        create_return), or the whole parcel has not arrived yet (check get_order
        tracking first — it may still be in transit or a split shipment).

        `type` is one of: damaged, defective, wrong_item, missing_item,
        missing_part. Photos help with the carrier but are never required for
        the customer to be made whole, so do not withhold a resolution for them.
        """
        body: dict[str, Any] = {
            "type": type,
            "description": description,
            "photos_provided": photos_provided,
        }
        if order_item_id is not None:
            body["order_item_id"] = order_item_id
        return await client.post(f"/orders/{order_id}/claims", body)

    @tool
    async def cancel_order(
        order_id: int, reason: str, customer_confirmed: bool
    ) -> dict[str, Any]:
        """Cancel an order that has not shipped yet.

        Use when: get_resolution_options says cancellation is still possible and
        the customer has agreed.

        Do not use when: the order has already shipped — it cannot be cancelled,
        and the honest answer is refuse-at-the-door or a return. Do not use
        without explicit confirmation: cancelling is not reversible.
        """
        if not customer_confirmed:
            return {
                "ok": False,
                "error": {
                    "code": "confirmation_required",
                    "message": "Cancellation not attempted: the customer has not agreed yet.",
                },
            }
        return await client.post(
            f"/orders/{order_id}/cancel",
            {"reason": reason, "customer_confirmed": True},
        )

    @tool
    async def issue_goodwill_credit(order_id: int) -> dict[str, Any]:
        """Grant the published delay-compensation store credit for a late order.

        Use when: get_order shows the order is late and the customer is raising
        the delay. The amount is decided by policy from the lateness tier
        (0/5/15 USD) — you do not choose it, and you cannot grant more.

        Do not use when: the order is not late, or a goodwill credit has already
        been granted on it (one per order). For anything beyond the published
        tiers, escalate with create_ticket instead of improvising.
        """
        return await client.post(f"/orders/{order_id}/goodwill-credit", {})

    return [create_refund, create_return, create_claim, cancel_order, issue_goodwill_credit]
