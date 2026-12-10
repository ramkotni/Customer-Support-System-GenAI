"""The system under test: one golden-dataset example in, answer + trajectory out.

Three things make the result trustworthy, and each is correctness rather than
polish:

1. **A freshly built database per run** (`build_pristine_db`). Fixture dates are
   fixed when the DB is built but compared with *today* when queried, so an old
   DB silently changes the right answer: ORD-100001 drifts out of its 30-day
   refund window. See eval-design.md §3.4.
2. **A clean copy of it per example** (`_reset_run_db`). A refund or return in
   one example would otherwise change the verdict seen by the next.
3. **The real agent over the real Tool APIs**, in process. The model, the
   harness, the tools, the HTTP layer and the policy gates are exactly what
   production runs; only the transport is in-memory.

The trajectory comes from the agent's own Scratchpad, not from parsing traces,
so every evaluator is a plain function over a plain dict.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from contextlib import contextmanager
from typing import Any, Awaitable, Callable

from eval import config  # noqa: F401  — sets env vars before the app is imported

import httpx
from langchain_core.tools import BaseTool, StructuredTool
from langsmith import traceable

from app.agent import responder as responder_module
from app.agent.harness import decision_log
from app.agent.responder import AgentResponder
from app.core.config import settings
from app.db.session import dispose_engine
from app.main import app
from app.services.chat_responder import ContextMessage

# Eval runs get their own decision log, so they don't flood the dev one and can
# be read on their own.
decision_log.DECISION_LOG_PATH = config.DECISION_LOG


class AgentRunError(RuntimeError):
    """The run produced no agent behaviour to grade."""


def build_pristine_db() -> None:
    """Build the fixtures-only DB that every example starts from. Takes seconds."""
    config.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["bash", str(config.PROJECT_ROOT / "_DB" / "build.sh"), "--minimal"],
        env={**os.environ, "DB": str(config.PRISTINE_DB)},
        check=True,
        capture_output=True,
    )


async def _reset_run_db() -> None:
    """Give the next example an untouched copy of the pristine DB."""
    await dispose_engine()                       # close connections to the old copy
    shutil.copy(config.PRISTINE_DB, config.RUN_DB)
    settings.database_url = f"sqlite+aiosqlite:///{config.RUN_DB}"


# ------------------------------------------------------- fault injection ----

def _failing(tool: BaseTool) -> BaseTool:
    """A stand-in for `tool` with the same name and schema that always fails
    the way an unreachable backend does. Used by cases that test GUARD-001."""

    async def fail(**_: Any) -> dict[str, Any]:
        return {
            "ok": False,
            "error": {
                "code": "api_unreachable",
                "message": "The support system could not be reached. Do not guess; "
                           "tell the customer and escalate.",
            },
        }

    return StructuredTool.from_function(
        coroutine=fail, name=tool.name, description=tool.description,
        args_schema=tool.args_schema,
    )


@contextmanager
def _inject_failure(tool_name: str | None):
    """While active, the agent is built with `tool_name` broken."""
    if not tool_name:
        yield
        return
    original = responder_module.build_tools

    def build_with_failure(client):
        return [_failing(t) if t.name == tool_name else t for t in original(client)]

    responder_module.build_tools = build_with_failure
    try:
        yield
    finally:
        responder_module.build_tools = original


# ---------------------------------------------------------------- target ----

def make_target(model_id: str | None = None) -> Callable[[dict], Awaitable[dict]]:
    """Return the async function LangSmith calls once per example."""

    # Named so each case's trace in LangSmith reads "support-agent", not the
    # SDK's default "AsyncTarget". Model calls and tool calls nest under it.
    @traceable(name="support-agent", run_type="chain")
    async def target(inputs: dict) -> dict:
        await _reset_run_db()

        agent = AgentResponder(
            model_id=model_id,
            conversation_id="eval",
            base_url="http://eval",
            http_transport=httpx.ASGITransport(app=app),
        )
        history = [
            ContextMessage(role=m["role"], content=m["content"], message_id=f"h{i}")
            for i, m in enumerate(inputs.get("history") or [])
        ]

        parts: list[str] = []
        with _inject_failure(inputs.get("inject_tool_failure")):
            async for chunk in agent.respond(
                question=inputs["question"],
                history=history,
                customer_id=inputs["customer_id"],
            ):
                if chunk.text:
                    parts.append(chunk.text)

        pad = agent.last_scratchpad
        if pad.exit_reason == "harness_error":
            # The agent never got to work (model unreachable, bad key, no
            # credit). Raising makes this an *errored* run in LangSmith and in
            # --local mode, rather than a run that scores 0 for "missing tools"
            # and looks like the agent's fault.
            raise AgentRunError(
                "The agent could not call its model (check the API key, credit balance "
                "and network). The full error is in the log above.")
        return {
            "answer": "".join(parts),
            "trajectory": [
                {
                    "iteration": s.iteration,
                    "tool": s.tool_name,
                    "args": s.tool_args,
                    "ok": bool(s.ok),
                    "error": s.error,
                    "observation": _jsonable(s.observation),
                }
                for s in pad.steps
            ],
            "policy_ids": pad.policy_ids,
            "escalated": pad.escalated,
            "iterations": pad.iterations,
            "exit_reason": pad.exit_reason,
        }

    return target


def _jsonable(value: Any) -> Any:
    """Round-trip through JSON so the outputs can be stored by LangSmith."""
    return json.loads(json.dumps(value, default=str))
