"""Context engineering — the two compression triggers.

Both work the same way: summarise the *older* material, keep the *recent*
material exactly. What the model is actively reasoning over has to stay
verbatim; what it has moved past can be a summary.

Trigger 1 — conversation depth. Past `HISTORY_TURN_LIMIT` turns, everything
except the last `HISTORY_KEEP_VERBATIM` turns collapses into one summary. The
recent turns are kept exactly because a support conversation's live thread is
usually one or two exchanges deep ("which order?" → "that one"), and
summarising those loses the referents the next answer depends on.

Trigger 2 — tool-result volume. When tool schemas plus accumulated results pass
`TOOL_BUDGET_SHARE` of the context window, older results collapse. **Tool
names, descriptions and schemas are never touched.** The inventory is what lets
the model pick the right tool; shrinking it to save tokens would trade accuracy
for the wrong saving.

Summarising costs one LLM call, so summaries are cached on the scratchpad: a
ten-iteration loop summarises a given stretch of history once, not ten times.
"""
from __future__ import annotations

import hashlib
from collections.abc import Awaitable, Callable

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage

from app.agent.config import (
    HISTORY_KEEP_VERBATIM,
    HISTORY_TURN_LIMIT,
    TOOL_KEEP_VERBATIM,
)
from app.agent.harness.budget import estimate_tokens, tool_budget
from app.agent.harness.scratchpad import CompactionEvent, Scratchpad
from app.core.logging import get_logger

logger = get_logger("app.agent.compaction")

#: An async callable that turns a block of text into a shorter one.
Summariser = Callable[[str], Awaitable[str]]

HISTORY_SUMMARY_PREFIX = "Summary of earlier conversation"
TOOL_SUMMARY_PREFIX = "Summary of earlier tool results"


class Compactor:
    """Applies both triggers. The summariser is injected so this is testable
    without an LLM, and so compaction can use a cheaper model than the answer."""

    def __init__(self, summarise: Summariser, scratchpad: Scratchpad) -> None:
        self._summarise = summarise
        self._scratchpad = scratchpad

    async def _cached_summary(self, key_material: str, text: str) -> str:
        key = hashlib.sha256(key_material.encode("utf-8")).hexdigest()[:16]
        cached = self._scratchpad.summaries.get(key)
        if cached is not None:
            return cached
        summary = (await self._summarise(text)).strip()
        self._scratchpad.summaries[key] = summary
        return summary

    # --------------------------- trigger 1: history -------------------------
    async def compact_history(self, messages: list[BaseMessage]) -> list[BaseMessage]:
        """Collapse older conversation turns into a single summary message.

        `messages` is the prior conversation only — alternating human/AI pairs,
        oldest first. The current question is not part of it.
        """
        turns = len(messages) // 2
        if turns <= HISTORY_TURN_LIMIT:
            return messages

        keep_from = len(messages) - (HISTORY_KEEP_VERBATIM * 2)
        older, recent = messages[:keep_from], messages[keep_from:]
        if not older:
            return messages

        before = estimate_tokens([m.content for m in older])
        transcript = "\n\n".join(
            f"{'Customer' if isinstance(m, HumanMessage) else 'Assistant'}: {m.content}"
            for m in older
        )
        summary = await self._cached_summary(f"history:{transcript}", transcript)
        after = estimate_tokens(summary)

        self._scratchpad.record_compaction(
            CompactionEvent(
                trigger="history",
                tokens_before=before,
                tokens_after=after,
                items_compacted=len(older),
            )
        )
        logger.info("compacted_history",
                    extra={"turns": turns, "before": before, "after": after})

        return [HumanMessage(content=f"[{HISTORY_SUMMARY_PREFIX}: {summary}]"), *recent]

    # ------------------------ trigger 2: tool results -----------------------
    async def compact_tool_results(
        self, messages: list[BaseMessage], *, context_window: int, schema_tokens: int
    ) -> list[BaseMessage]:
        """Collapse older tool results once they pass the tool budget.

        Returns `messages` unchanged when under budget, which is the common
        case — on a 1M-window model a support turn rarely gets close.
        """
        tool_indexes = [i for i, m in enumerate(messages) if isinstance(m, ToolMessage)]
        if len(tool_indexes) <= TOOL_KEEP_VERBATIM:
            return messages

        result_tokens = estimate_tokens(
            [messages[i].content for i in tool_indexes]
        )
        budget = tool_budget(context_window)
        if schema_tokens + result_tokens <= budget:
            return messages

        # Keep the most recent results exactly; summarise what came before.
        stale = tool_indexes[:-TOOL_KEEP_VERBATIM]
        before = estimate_tokens([messages[i].content for i in stale])
        transcript = "\n\n".join(
            f"{messages[i].name or 'tool'}: {messages[i].content}" for i in stale
        )
        summary = await self._cached_summary(f"tools:{transcript}", transcript)
        after = estimate_tokens(summary)

        self._scratchpad.record_compaction(
            CompactionEvent(
                trigger="tool_results",
                tokens_before=before,
                tokens_after=after,
                items_compacted=len(stale),
            )
        )
        logger.info("compacted_tool_results",
                    extra={"count": len(stale), "before": before, "after": after})

        # Replace each stale ToolMessage's content in place. Rewriting rather
        # than deleting keeps every tool_call_id answered — dropping a
        # ToolMessage whose tool_call_id is still referenced is a provider error.
        stale_set = set(stale)
        first = stale[0]
        out: list[BaseMessage] = []
        for i, message in enumerate(messages):
            if i not in stale_set:
                out.append(message)
                continue
            assert isinstance(message, ToolMessage)
            content = (
                f"[{TOOL_SUMMARY_PREFIX}: {summary}]" if i == first
                else "[compacted — see the summary above]"
            )
            out.append(
                ToolMessage(
                    content=content,
                    tool_call_id=message.tool_call_id,
                    name=message.name,
                )
            )
        return out


def llm_summariser(model) -> Summariser:
    """A summariser backed by a chat model (the cheap one, not the user's pick)."""
    from app.agent.prompts import compaction_prompt

    async def summarise(text: str) -> str:
        response = await model.ainvoke(
            [
                HumanMessage(content=f"{compaction_prompt()}\n\n---\n\n{text}"),
            ]
        )
        return response.content if isinstance(response, AIMessage) else str(response)

    return summarise
