"""The tool inventory — the list bound to every LLM call.

Thirteen tools: twelve over the Tool APIs, plus policy retrieval. The count is
deliberate. Measured from the OpenAPI schema, a realistic tool definition costs
250–400 tokens, so mapping all 27 endpoints one-to-one would spend 7–11k tokens
on *every* call before any conversation. Worse, near-duplicate options degrade
selection accuracy: an agent choosing between `get_order`, `get_order_status`,
`get_order_items` and `get_order_invoice` burns turns deciding, and each wrong
pick is another round trip. See `docs/api-prioritization.md`.

Tools are built per request, not module-level, because each one closes over a
client scoped to the asking customer. That is what makes it impossible for the
model to request another customer's data — `customer_id` is not a parameter of
any tool.
"""
from __future__ import annotations

from langchain_core.tools import BaseTool

from app.agent.tools.actions import action_tools
from app.agent.tools.client import ToolAPIClient
from app.agent.tools.orders import order_tools
from app.agent.tools.policy import policy_tools
from app.agent.tools.support import support_tools

#: Tools that change state. Listed so the harness and the decision log can
#: distinguish a read from an irreversible action.
WRITE_TOOLS: frozenset[str] = frozenset({
    "create_refund",
    "create_return",
    "create_claim",
    "cancel_order",
    "issue_goodwill_credit",
    "create_ticket",
})

#: Creating one of these means the conversation was handed to a human.
ESCALATION_TOOLS: frozenset[str] = frozenset({"create_ticket"})


def build_tools(client: ToolAPIClient) -> list[BaseTool]:
    """The full inventory, bound to one customer's scoped client."""
    return [
        *order_tools(client),
        *action_tools(client),
        *support_tools(client),
        *policy_tools(),
    ]


def tool_names(tools: list[BaseTool]) -> list[str]:
    return [t.name for t in tools]
