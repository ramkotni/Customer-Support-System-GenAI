"""Append-only, human-readable record of what the agent decided and why.

The brief asks for a file that can be read after a run. That is what this is —
Markdown, one section per run, meant for a person during development. The app
already emits structured JSON logs for machine consumption; this is the other
thing.

Writing never fails a run: if the log cannot be written, the failure is logged
and the customer still gets their answer.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

from app.agent.config import DECISION_LOG_PATH, PROMPT_VERSION
from app.agent.harness.scratchpad import Scratchpad
from app.core.logging import get_logger

logger = get_logger("app.agent.decision_log")

_MAX_CELL = 160


def _cell(value: Any) -> str:
    """Render a value for a Markdown table cell, truncated and pipe-safe."""
    if value is None:
        return "—"
    if isinstance(value, str):
        text = value
    else:
        try:
            text = json.dumps(value, default=str, ensure_ascii=False)
        except (TypeError, ValueError):
            text = str(value)
    text = " ".join(text.split())
    if len(text) > _MAX_CELL:
        text = text[: _MAX_CELL - 1] + "…"
    return text.replace("|", "\\|")


def render(scratchpad: Scratchpad) -> str:
    """Render one run as a Markdown section."""
    s = scratchpad
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    lines: list[str] = [
        f"## Run {stamp} · {s.run_id} · {s.conversation_id or 'no-conversation'}",
        "",
        f"- **Question:** {_cell(s.question)}",
        f"- **Model:** {s.model_id or '—'} · **Customer:** {s.customer_id or '—'} "
        f"· **Prompt:** system.md v{PROMPT_VERSION}",
        f"- **Outcome:** {s.exit_reason or 'unknown'} · {s.iterations} iteration"
        f"{'' if s.iterations == 1 else 's'} · {s.elapsed_ms} ms",
        "",
    ]

    if s.steps:
        lines += [
            "| # | Action | Arguments | Observation | Result |",
            "|---|---|---|---|---|",
        ]
        for step in s.steps:
            outcome = "ok" if step.ok else f"**error** — {_cell(step.error)}"
            lines.append(
                f"| {step.iteration} | `{step.tool_name}` | {_cell(step.tool_args)} "
                f"| {_cell(_summarise_observation(step.observation))} | {outcome} |"
            )
        lines.append("")
    else:
        lines += ["_No tools were called._", ""]

    if s.compactions:
        for event in s.compactions:
            lines.append(
                f"- **Compaction ({event.trigger}):** {event.items_compacted} item"
                f"{'' if event.items_compacted == 1 else 's'}, "
                f"{event.tokens_before} → {event.tokens_after} tokens "
                f"(saved {event.saved})"
            )
    else:
        lines.append("- **Compaction:** none")

    lines += [
        f"- **Policies cited:** {', '.join(s.policy_ids) or 'none'}",
        f"- **Escalated:** {'yes' if s.escalated else 'no'}",
        f"- **Exit:** {s.exit_reason or 'unknown'}",
        "",
        "---",
        "",
    ]
    return "\n".join(lines)


def _summarise_observation(observation: Any) -> str:
    """One readable line per observation, rather than a wall of JSON."""
    if not isinstance(observation, dict):
        return observation if isinstance(observation, str) else str(observation)

    if observation.get("ok") is False:
        error = observation.get("error") or {}
        return f"{error.get('code', 'error')}: {error.get('message', '')}"

    data = observation.get("data")
    if isinstance(data, dict):
        if isinstance(data.get("articles"), list):
            ids = [a.get("policy_id") for a in data["articles"] if isinstance(a, dict)]
            return f"{len(ids)} policy article(s): {', '.join(filter(None, ids))}"
        if isinstance(data.get("orders"), list):
            return f"{len(data['orders'])} order(s) matched"
        return ", ".join(sorted(data.keys()))
    return _cell(data)


def write(scratchpad: Scratchpad) -> None:
    """Append one run to the decision log. Never raises."""
    try:
        DECISION_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        with DECISION_LOG_PATH.open("a", encoding="utf-8") as handle:
            handle.write(render(scratchpad))
    except OSError:
        # A missing dev log must not cost the customer their answer.
        logger.exception("decision_log_write_failed",
                         extra={"path": str(DECISION_LOG_PATH)})
