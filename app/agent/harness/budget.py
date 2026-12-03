"""Token accounting for the context budget.

Counts are **estimates**, and deliberately so. An exact count needs the
provider's own tokenizer (Anthropic's `count_tokens`, for instance), which
means a network call per measurement — on every loop iteration, for a number
only used to decide whether to compact. A character-based estimate is free,
instant, provider-neutral, and accurate enough for a threshold that triggers at
20% of a context window.

Where exactness would matter, the test suite asserts on the estimate, so the
number the harness acts on is the number under test.
"""
from __future__ import annotations

import json
from typing import Any

from app.agent.config import TOOL_BUDGET_SHARE

#: Average characters per token for English prose with JSON mixed in. Measured
#: against the system prompt (3,264 chars ≈ 860 tokens).
CHARS_PER_TOKEN = 3.8


def estimate_tokens(value: Any) -> int:
    """Estimate the token cost of a string, or of anything JSON-serialisable."""
    if value is None:
        return 0
    if isinstance(value, str):
        text = value
    else:
        try:
            text = json.dumps(value, default=str)
        except (TypeError, ValueError):
            text = str(value)
    return int(len(text) / CHARS_PER_TOKEN) + 1


def tool_budget(context_window: int) -> int:
    """Tokens allowed for tool schemas plus accumulated tool results."""
    return int(context_window * TOOL_BUDGET_SHARE)


def tool_schema_tokens(tools: list) -> int:
    """Roughly what the bound tool definitions cost on every call."""
    total = 0
    for tool in tools:
        total += estimate_tokens(getattr(tool, "name", ""))
        total += estimate_tokens(getattr(tool, "description", ""))
        try:
            total += estimate_tokens(tool.args)
        except Exception:  # pragma: no cover - a tool without an args schema
            pass
    return total
