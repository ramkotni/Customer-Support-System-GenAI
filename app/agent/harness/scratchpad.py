"""Short-term memory for one agent run.

Created when `respond()` is called, discarded when it returns. Long-term memory
is out of scope: durable conversation state already lives in the database from
Phase 2, and the scratchpad deliberately does not duplicate it.

It is also the source of the two things the run produces besides the answer:
the `meta` chunk the UI renders as chips (tools used, policies cited, whether it
escalated), and the decision log.
"""
from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Step:
    """One iteration of reason → act → observe."""

    iteration: int
    tool_name: str
    tool_args: dict[str, Any]
    observation: Any = None
    ok: bool | None = None
    error: str | None = None
    latency_ms: int | None = None

    @property
    def is_error(self) -> bool:
        return self.ok is False


@dataclass
class CompactionEvent:
    """One compaction, with the numbers that show whether it earned its keep."""

    trigger: str            # 'history' | 'tool_results'
    tokens_before: int
    tokens_after: int
    items_compacted: int

    @property
    def saved(self) -> int:
        return max(self.tokens_before - self.tokens_after, 0)


@dataclass
class Scratchpad:
    """Working notes for a single question."""

    conversation_id: str | None = None
    customer_id: int | None = None
    model_id: str | None = None
    question: str = ""

    run_id: str = field(default_factory=lambda: f"run_{uuid.uuid4().hex[:8]}")
    started_at: float = field(default_factory=time.monotonic)

    steps: list[Step] = field(default_factory=list)
    compactions: list[CompactionEvent] = field(default_factory=list)
    #: Cached summaries, so a 10-iteration loop does not re-summarise the same
    #: history ten times.
    summaries: dict[str, str] = field(default_factory=dict)

    iterations: int = 0
    exit_reason: str | None = None
    answer: str = ""

    # ------------------------------ recording -------------------------------
    def record_step(self, step: Step) -> None:
        self.steps.append(step)

    def record_compaction(self, event: CompactionEvent) -> None:
        self.compactions.append(event)

    # ------------------------------- outputs --------------------------------
    @property
    def tools_used(self) -> list[str]:
        """Tool names in first-use order — order matters for reading a trace."""
        seen: dict[str, None] = {}
        for step in self.steps:
            seen.setdefault(step.tool_name, None)
        return list(seen)

    @property
    def policy_ids(self) -> list[str]:
        """Every `policy_id` the agent actually retrieved, in first-seen order."""
        seen: dict[str, None] = {}
        for step in self.steps:
            for article in _articles(step.observation):
                pid = article.get("policy_id")
                if pid:
                    seen.setdefault(str(pid), None)
        return list(seen)

    @property
    def citations(self) -> list[str]:
        """KB file paths behind the answer — what the UI shows as chips."""
        seen: dict[str, None] = {}
        for step in self.steps:
            for article in _articles(step.observation):
                path = article.get("file_path")
                if path:
                    seen.setdefault(str(path), None)
        return list(seen)

    @property
    def escalated(self) -> bool:
        from app.agent.tools import ESCALATION_TOOLS

        return any(
            step.tool_name in ESCALATION_TOOLS and step.ok for step in self.steps
        )

    @property
    def had_tool_error(self) -> bool:
        return any(step.is_error for step in self.steps)

    @property
    def elapsed_ms(self) -> int:
        return int((time.monotonic() - self.started_at) * 1000)


def _articles(observation: Any) -> list[dict]:
    """Pull `search_policy` results out of an observation, defensively."""
    if not isinstance(observation, dict):
        return []
    data = observation.get("data")
    if not isinstance(data, dict):
        return []
    articles = data.get("articles")
    return [a for a in articles if isinstance(a, dict)] if isinstance(articles, list) else []
