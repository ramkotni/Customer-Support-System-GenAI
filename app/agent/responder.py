"""`AgentResponder` — the harness behind the Phase 2 chat endpoints.

This is the whole integration. It implements the `ChatResponder` protocol that
`app/services/chat_responder.py` defines, so swapping the placeholder for the
real agent is one line in `app/api/deps.py` and nothing else in the backend or
the frontend changes.

What it owes the caller, per that contract:

* yield `ResponseChunk(text=…)` repeatedly, then one `ResponseChunk(meta=…)`;
* never emit intermediate reasoning as text (the loop guarantees this);
* let `asyncio.CancelledError` propagate, so Phase 2 can keep the partial
  answer and mark the turn errored.
"""
from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

from app.agent import models
from app.agent.harness import decision_log
from app.agent.harness.compaction import Compactor, llm_summariser
from app.agent.harness.loop import AgentLoop
from app.agent.harness.scratchpad import Scratchpad
from app.agent.tools import build_tools
from app.agent.tools.client import ToolAPIClient
from app.core.logging import get_logger
from app.services.chat_responder import ContextMessage, ResponseChunk, ResponseMeta

logger = get_logger("app.agent.responder")

#: Compaction summaries use the cheapest available model, not the customer's
#: choice: summary quality barely moves with model size and the cost is per
#: turn. Falls back to the chosen model if Haiku is not configured.
COMPACTION_MODEL_ID = "claude-haiku-5-5"


class AgentResponder:
    """Answers a support question with the agent harness."""

    def __init__(
        self,
        *,
        model_id: str | None = None,
        conversation_id: str | None = None,
        http_transport=None,
        base_url: str | None = None,
    ) -> None:
        # `http_transport` / `base_url` exist so tests can point the tool layer
        # at the ASGI app directly instead of a live server.
        self._model_id = model_id
        self._conversation_id = conversation_id
        self._http_transport = http_transport
        self._base_url = base_url
        #: The most recent run's working notes — every tool call, its arguments
        #: and observation. Read by the evaluation harness (`eval/target.py`)
        #: to score the agent's trajectory, not only its final answer.
        self.last_scratchpad: Scratchpad | None = None

    async def respond(
        self,
        *,
        question: str,
        history: list[ContextMessage],
        customer_id: int,
    ) -> AsyncIterator[ResponseChunk]:
        spec = models.resolve(self._model_id)
        pad = Scratchpad(
            conversation_id=self._conversation_id,
            customer_id=customer_id,
            model_id=spec.id,
            question=question,
        )
        self.last_scratchpad = pad

        client = ToolAPIClient(
            customer_id,
            base_url=self._base_url,
            transport=self._http_transport,
        )
        try:
            tools = build_tools(client)
            loop = AgentLoop(
                model=models.get_chat_model(spec.id),
                tools=tools,
                compactor=Compactor(
                    llm_summariser(models.get_chat_model(_compaction_model_id(spec.id))),
                    pad,
                ),
                scratchpad=pad,
                context_window=spec.context_window,
            )

            async for chunk in loop.run(question, _to_messages(history)):
                yield ResponseChunk(text=chunk)

            yield ResponseChunk(
                meta=ResponseMeta(
                    tools=pad.tools_used,
                    citations=pad.citations,
                    escalated=pad.escalated,
                )
            )

        except asyncio.CancelledError:
            pad.exit_reason = pad.exit_reason or "cancelled"
            raise
        finally:
            await client.aclose()
            decision_log.write(pad)
            logger.info(
                "agent_run_complete",
                extra={
                    "run_id": pad.run_id,
                    "model": spec.id,
                    "iterations": pad.iterations,
                    "exit_reason": pad.exit_reason,
                    "tools": pad.tools_used,
                    "policies": pad.policy_ids,
                    "escalated": pad.escalated,
                    "elapsed_ms": pad.elapsed_ms,
                },
            )


def _compaction_model_id(chosen: str) -> str:
    """The cheap model for summaries, or the chosen one if it is unavailable."""
    available = {s.id for s in models.available_models()}
    return COMPACTION_MODEL_ID if COMPACTION_MODEL_ID in available else chosen


def _to_messages(history: list[ContextMessage]) -> list[BaseMessage]:
    """Prior turns as LangChain messages.

    Only customer-visible text crosses over — not the previous turn's tool calls
    or observations. Those were working notes for a question already answered;
    replaying them multiplies context for no gain.
    """
    out: list[BaseMessage] = []
    for message in history:
        if message.role == "human":
            out.append(HumanMessage(content=message.content))
        else:
            out.append(AIMessage(content=message.content))
    return out
