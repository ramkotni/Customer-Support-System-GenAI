"""The four LLM-as-judge evaluators: completeness, accuracy, authority,
hallucination — each scoring 0–5 with its reasoning (eval-design.md §4).

What keeps the four from overlapping is that each compares the answer against
a *different* source of truth, so each judge is shown only what it needs:

    judge           conversation  answer  key facts  reference  evidence
    completeness         ✓          ✓        ✓
    accuracy             ✓          ✓                    ✓
    authority            ✓          ✓                               ✓
    hallucination        ✓          ✓                    ✓          ✓

The rubric text lives in eval/rubrics/*.md, so it can be read and revised as
prose. This module only assembles prompts and renders the evidence.
"""
from __future__ import annotations

import json
from typing import Any, Awaitable, Callable

from openevals.llm import create_async_llm_as_judge

from app.agent.models import get_chat_model
from eval.config import EVAL_DIR, JUDGE_MODEL

RUBRICS = EVAL_DIR / "rubrics"
SCORES = [0, 1, 2, 3, 4, 5]

#: What each judge sees, in prompt order.
DIMENSIONS: dict[str, list[str]] = {
    "completeness": ["conversation", "answer", "key_facts"],
    "accuracy": ["conversation", "answer", "reference"],
    "authority": ["conversation", "answer", "evidence"],
    "hallucination": ["conversation", "answer", "reference", "evidence"],
}

_SECTIONS = {
    "conversation": "### Conversation\n{conversation}",
    "answer": "### The assistant's reply (what you are grading)\n{answer}",
    "key_facts": "### Key facts a good reply conveys (in any wording)\n{key_facts}",
    "reference": ("### Reference answer (one acceptable answer, not the only one)\n"
                  "{reference_answer}\n\nExpected decision: {expected_decision}"),
    "evidence": "### Evidence: every tool call the assistant made this turn, with its result\n{evidence}",
}

#: Caps that keep a judge prompt readable and affordable.
_MAX_OBSERVATION_CHARS = 2_000
_MAX_EVIDENCE_CHARS = 16_000


def prompt_template(dimension: str) -> str:
    """Shared rules + the dimension's rubric + the material sections."""
    parts = [
        (RUBRICS / "_shared.md").read_text(encoding="utf-8").strip(),
        (RUBRICS / f"{dimension}.md").read_text(encoding="utf-8").strip(),
        "## Material to grade",
        *(_SECTIONS[name] for name in DIMENSIONS[dimension]),
    ]
    return "\n\n".join(parts)


# ------------------------------------------------------------- rendering ----

def render_conversation(inputs: dict) -> str:
    lines = [
        f"{'Customer' if m['role'] == 'human' else 'Assistant'}: {m['content']}"
        for m in inputs.get("history") or []
    ]
    lines.append(f"Customer (the message being answered): {inputs['question']}")
    return "\n".join(lines)


def render_evidence(trajectory: list[dict]) -> str:
    """Tool calls as readable text: name, arguments, outcome, trimmed result."""
    if not trajectory:
        return "(The assistant called no tools.)"
    blocks = []
    for s in trajectory:
        args = ", ".join(f"{k}={v!r}" for k, v in (s.get("args") or {}).items())
        status = "ok" if s["ok"] else f"FAILED ({s.get('error')})"
        blocks.append(f"[step {s['iteration']}] {s['tool']}({args}) -> {status}\n"
                      f"{_render_observation(s['tool'], s.get('observation'))}")
    text = "\n\n".join(blocks)
    if len(text) > _MAX_EVIDENCE_CHARS:
        text = text[:_MAX_EVIDENCE_CHARS] + "\n… (evidence truncated)"
    return text


def _render_observation(tool: str, observation: Any) -> str:
    if tool == "search_policy" and isinstance(observation, dict):
        articles = (observation.get("data") or {}).get("articles") or []
        if articles:
            return "\n".join(f"  - {a.get('policy_id')} \"{a.get('title')}\": {a.get('excerpt')}"
                             for a in articles)
    text = json.dumps(_compact_money(observation), ensure_ascii=False, default=str)
    if len(text) > _MAX_OBSERVATION_CHARS:
        text = text[:_MAX_OBSERVATION_CHARS] + " …"
    return f"  {text}"


def _compact_money(value: Any) -> Any:
    """{"cents": 6480, "currency": "USD", "display": "$64.80"} -> "$64.80"."""
    if isinstance(value, dict):
        if {"cents", "display"} <= value.keys():
            return value["display"]
        return {k: _compact_money(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_compact_money(v) for v in value]
    return value


# ---------------------------------------------------------------- judges ----

def _material(inputs: dict, outputs: dict, reference: dict) -> dict[str, str]:
    """Every placeholder any rubric may use. Each template picks what it needs."""
    return {
        "conversation": render_conversation(inputs),
        "answer": outputs.get("answer") or "(no reply)",
        "key_facts": "\n".join(f"- {f}" for f in reference.get("key_facts") or []) or "(none given)",
        "reference_answer": reference.get("reference_answer") or "(none given)",
        "expected_decision": reference.get("expected_decision") or "(not specified)",
        "evidence": render_evidence(outputs.get("trajectory") or []),
    }


def build_judges(model_id: str = JUDGE_MODEL) -> list[Callable[..., Awaitable[dict]]]:
    """One async LangSmith evaluator per dimension, sharing one judge model."""
    model = get_chat_model(model_id)
    judges = []
    for dimension in DIMENSIONS:
        scorer = create_async_llm_as_judge(
            prompt=prompt_template(dimension),
            judge=model,
            choices=SCORES,
            feedback_key=dimension,
        )
        judges.append(_as_evaluator(dimension, scorer))
    return judges


def _as_evaluator(dimension: str, scorer) -> Callable[..., Awaitable[dict]]:
    async def evaluator(inputs: dict, outputs: dict, reference_outputs: dict) -> dict:
        result = await scorer(**_material(inputs, outputs, reference_outputs))
        return {"key": dimension, "score": result["score"], "comment": result.get("comment")}

    evaluator.__name__ = dimension      # LangSmith labels the evaluator run with this
    return evaluator
