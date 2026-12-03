"""The ReAct loop: reason → act → observe, until the model stops asking for tools.

Hand-rolled rather than LangGraph's `create_react_agent` because this phase
needs explicit control at four points inside the loop — the exit criteria, both
compaction triggers, the decision log, and emitting *only* the final answer.
Wiring those into the prebuilt graph through callbacks is more total complexity,
and much less legible, than the ~100 lines below. LangChain still does the heavy
lifting: provider abstraction, tool schemas generated from Python signatures,
and message types.

Why the loop does not stream every model call
---------------------------------------------
The UI renders every text chunk as the assistant's reply, so intermediate
reasoning must never reach it. But whether a given model turn *is* the final
answer is only knowable after it returns: if it carries tool calls, it is not.
So the loop calls the model without streaming and emits text only once a turn
comes back with no tool calls. The answer is then chunked so the UI still
animates. The cost is time-to-first-token on the last hop; the benefit is that
half-formed reasoning can never leak into a customer-visible answer.
"""
from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.tools import BaseTool

from app.agent.config import (
    HARNESS_ERROR_MESSAGE,
    MAX_ITERATIONS,
    MAX_ITERATIONS_MESSAGE,
)
from app.agent.harness.budget import tool_schema_tokens
from app.agent.harness.compaction import Compactor
from app.agent.harness.scratchpad import Scratchpad, Step
from app.agent.prompts import system_prompt
from app.core.logging import get_logger

logger = get_logger("app.agent.loop")

# Exit reasons, recorded in the decision log.
EXIT_ANSWERED = "answered"
EXIT_MAX_ITERATIONS = "max_iterations"
EXIT_HARNESS_ERROR = "harness_error"


class AgentLoop:
    """One configured agent. Call `run()` once per question."""

    def __init__(
        self,
        *,
        model,
        tools: list[BaseTool],
        compactor: Compactor,
        scratchpad: Scratchpad,
        context_window: int,
        max_iterations: int = MAX_ITERATIONS,
    ) -> None:
        self._tools = tools
        self._by_name = {t.name: t for t in tools}
        self._model = model.bind_tools(tools) if tools else model
        self._compactor = compactor
        self._scratchpad = scratchpad
        self._context_window = context_window
        self._max_iterations = max_iterations
        self._schema_tokens = tool_schema_tokens(tools)

    async def run(
        self, question: str, history: list[BaseMessage] | None = None
    ) -> AsyncIterator[str]:
        """Answer one question, yielding the final answer in text chunks.

        Nothing is yielded until the answer is known, so no intermediate
        reasoning can reach the customer.
        """
        pad = self._scratchpad
        pad.question = question

        try:
            messages = await self._build_messages(question, history or [])

            for iteration in range(1, self._max_iterations + 1):
                pad.iterations = iteration

                response = await self._model.ainvoke(messages)
                tool_calls = getattr(response, "tool_calls", None) or []

                if not tool_calls:
                    # Normal exit: this turn is the answer.
                    pad.exit_reason = EXIT_ANSWERED
                    answer = _text_of(response)
                    pad.answer = answer
                    for chunk in _chunks(answer):
                        yield chunk
                    return

                messages.append(response)
                observations = await self._run_tools(tool_calls, iteration)
                messages.extend(observations)

                messages = await self._compactor.compact_tool_results(
                    messages,
                    context_window=self._context_window,
                    schema_tokens=self._schema_tokens,
                )

            # The cap is a design signal, not a customer problem: a repeated
            # max_iterations exit usually means an ambiguous tool description
            # or a tool that keeps failing. The full trace is in the log.
            pad.exit_reason = EXIT_MAX_ITERATIONS
            pad.answer = MAX_ITERATIONS_MESSAGE
            logger.warning("agent_max_iterations",
                           extra={"run_id": pad.run_id, "tools": pad.tools_used})
            for chunk in _chunks(MAX_ITERATIONS_MESSAGE):
                yield chunk

        except asyncio.CancelledError:
            # The customer pressed Stop. Phase 2 keeps the partial answer and
            # marks the turn errored; the harness must not swallow this.
            pad.exit_reason = "cancelled"
            raise

        except Exception:
            pad.exit_reason = EXIT_HARNESS_ERROR
            pad.answer = HARNESS_ERROR_MESSAGE
            logger.exception("agent_harness_error", extra={"run_id": pad.run_id})
            for chunk in _chunks(HARNESS_ERROR_MESSAGE):
                yield chunk

    # ------------------------------ internals -------------------------------
    async def _build_messages(
        self, question: str, history: list[BaseMessage]
    ) -> list[BaseMessage]:
        compacted = await self._compactor.compact_history(history)
        return [
            SystemMessage(content=system_prompt()),
            *compacted,
            HumanMessage(content=question),
        ]

    async def _run_tools(self, tool_calls: list[dict], iteration: int) -> list[ToolMessage]:
        """Execute this turn's tool calls concurrently, in the model's order.

        Every call gets a ToolMessage back, including failures — a provider
        errors if a `tool_call_id` goes unanswered, and `GUARD-001` requires the
        model to see a failure so it can escalate rather than guess.
        """
        results = await asyncio.gather(
            *(self._invoke_one(call, iteration) for call in tool_calls)
        )
        return list(results)

    async def _invoke_one(self, call: dict, iteration: int) -> ToolMessage:
        name = call.get("name", "")
        args = call.get("args") or {}
        call_id = call.get("id") or name
        tool = self._by_name.get(name)
        started = time.monotonic()

        if tool is None:
            # The model hallucinated a tool. Tell it plainly which exist.
            observation = {
                "ok": False,
                "error": {
                    "code": "unknown_tool",
                    "message": f"No tool named '{name}'. Available: "
                               f"{', '.join(sorted(self._by_name))}.",
                },
            }
            self._scratchpad.record_step(
                Step(iteration, name or "<unnamed>", args, observation,
                     ok=False, error="unknown_tool", latency_ms=0)
            )
            return _tool_message(observation, call_id, name)

        try:
            observation = await tool.ainvoke(args)
            ok = not (isinstance(observation, dict) and observation.get("ok") is False)
            error = None
            if not ok:
                error = (observation.get("error") or {}).get("code")
        except Exception as exc:
            # A tool raising is a harness bug, but the run continues: the model
            # sees the failure and can escalate.
            logger.exception("tool_raised", extra={"tool": name})
            observation = {
                "ok": False,
                "error": {
                    "code": "tool_failed",
                    "message": f"The {name} tool failed. Do not guess the answer; "
                               f"escalate if this blocks you.",
                },
            }
            ok, error = False, type(exc).__name__

        self._scratchpad.record_step(
            Step(iteration, name, args, observation, ok=ok, error=error,
                 latency_ms=int((time.monotonic() - started) * 1000))
        )
        return _tool_message(observation, call_id, name)


# -------------------------------- helpers -----------------------------------

def _tool_message(observation, call_id: str, name: str) -> ToolMessage:
    import json

    try:
        content = json.dumps(observation, default=str, ensure_ascii=False)
    except (TypeError, ValueError):  # pragma: no cover - defensive
        content = str(observation)
    return ToolMessage(content=content, tool_call_id=call_id, name=name)


def _text_of(response: BaseMessage) -> str:
    """Pull plain text out of a model response, whatever shape it arrives in."""
    content = getattr(response, "content", response)
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        # Some providers return content blocks rather than a bare string.
        parts = [
            block.get("text", "")
            for block in content
            if isinstance(block, dict) and block.get("type") == "text"
        ]
        return "".join(parts).strip()
    return str(content).strip()


def _chunks(text: str, words_per_chunk: int = 3) -> list[str]:
    """Split the answer into small pieces so the UI animates as it arrives."""
    if not text:
        return []
    import re

    tokens = re.findall(r"\S+\s*", text) or [text]
    return [
        "".join(tokens[i : i + words_per_chunk])
        for i in range(0, len(tokens), words_per_chunk)
    ]
