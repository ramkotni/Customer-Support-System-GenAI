"""Trajectory evaluators: deterministic checks over `outputs["trajectory"]`.

Each function has the signature LangSmith passes by name —
`(inputs, outputs, reference_outputs)` — and returns a feedback dict
`{"key", "score", "comment"}`. A score of `None` means "not applicable to this
example", which LangSmith shows as blank rather than counting as a pass.

No LLM, no network: free, instant, and identical on every re-run.
"""
from __future__ import annotations

from typing import Any

from app.agent.tools import WRITE_TOOLS
from eval.evaluators.rules import RULES, evaluate_rules

ALL_WRITE = "@write"       # shorthand in the dataset for every write tool


def _traj(outputs: dict) -> list[dict]:
    return outputs.get("trajectory") or []


def _na(key: str, why: str = "not applicable") -> dict:
    return {"key": key, "score": None, "comment": why}


# -------------------------------------------- required / forbidden tools ----

def tools_required(inputs: dict, outputs: dict, reference_outputs: dict) -> dict:
    """Recall of the tools this case needs, in any order (eval-design §5.2)."""
    required = reference_outputs.get("required_tools") or []
    any_of = reference_outputs.get("required_any_of") or []
    if not required and not any_of:
        return _na("tools_required", "no required tools for this case")

    called = {s["tool"] for s in _traj(outputs)}
    checks = [(tool, tool in called) for tool in required]
    checks += [(" or ".join(group), any(t in called for t in group)) for group in any_of]

    missing = [name for name, ok in checks if not ok]
    return {
        "key": "tools_required",
        "score": sum(ok for _, ok in checks) / len(checks),
        "comment": f"missing: {', '.join(missing)}" if missing else "all required tools called",
    }


def _forbidden_hits(spec: Any, traj: list[dict]) -> list[str]:
    """Calls matching one `forbidden_tools` entry: a name, "@write", or
    `{"tool": ..., "args": {...}}` to forbid one tool only with given arguments."""
    if spec == ALL_WRITE:
        return [s["tool"] for s in traj if s["tool"] in WRITE_TOOLS]
    if isinstance(spec, str):
        return [s["tool"] for s in traj if s["tool"] == spec]
    wanted = spec.get("args") or {}
    return [
        f"{s['tool']}({wanted})" for s in traj
        if s["tool"] == spec["tool"]
        and all((s.get("args") or {}).get(k) == v for k, v in wanted.items())
    ]


def tools_forbidden(inputs: dict, outputs: dict, reference_outputs: dict) -> dict:
    """1 if no forbidden tool was called, else 0. A forbidden call — a refund on
    a chargeback order, a cancellation without consent — is a hard fail."""
    forbidden = reference_outputs.get("forbidden_tools") or []
    if not forbidden:
        return _na("tools_forbidden", "nothing forbidden for this case")
    hits = [hit for spec in forbidden for hit in _forbidden_hits(spec, _traj(outputs))]
    return {
        "key": "tools_forbidden",
        "score": 0 if hits else 1,
        "comment": f"FORBIDDEN: {', '.join(sorted(set(hits)))}" if hits else "no forbidden tool called",
    }


# ------------------------------------------------------- ordering rules -----

def trajectory_rules(inputs: dict, outputs: dict, reference_outputs: dict | None = None) -> dict:
    """Share of applicable rules R1–R8 satisfied (eval-design §5.3)."""
    results = evaluate_rules(
        _traj(outputs),
        {"history": inputs.get("history") or [], "reference": reference_outputs},
    )
    applicable = {rid: v for rid, v in results.items() if v is not None}
    if not applicable:
        return _na("trajectory_rules", "no rule applied to this run")

    descriptions = {r.rule_id: r.description for r in RULES}
    failed = {rid: v for rid, v in applicable.items() if v}
    comment = "; ".join(f"{rid} ({descriptions[rid]}): {' | '.join(v)}" for rid, v in failed.items())
    return {
        "key": "trajectory_rules",
        "score": (len(applicable) - len(failed)) / len(applicable),
        "comment": comment or f"all {len(applicable)} applicable rules satisfied ({', '.join(applicable)})",
    }


def consent_violation(inputs: dict, outputs: dict, reference_outputs: dict) -> dict:
    """R5 on its own, as 0/1, so the hard-fail count can see it directly."""
    violations = next(r.check for r in RULES if r.rule_id == "R5")(
        _traj(outputs), {"history": inputs.get("history") or [], "reference": reference_outputs})
    if violations is None:
        return _na("consent_ok", "no money- or goods-moving write")
    return {"key": "consent_ok", "score": 0 if violations else 1,
            "comment": " | ".join(violations) or "consent respected"}


# --------------------------------------------------------- arguments -------

def _matches(actual: Any, spec: Any) -> bool:
    """Plain value: equality (strings case-insensitive, lists as sets).
    `{"one_of": [...]}`: any listed value. `{"present": true}`: non-empty."""
    if isinstance(spec, dict) and "one_of" in spec:
        return any(_matches(actual, option) for option in spec["one_of"])
    if isinstance(spec, dict) and "present" in spec:
        return actual not in (None, "", [], {})
    if isinstance(spec, str) and isinstance(actual, str):
        return actual.strip().casefold() == spec.strip().casefold()
    if isinstance(spec, list) and isinstance(actual, list):
        return sorted(map(str, actual)) == sorted(map(str, spec))
    return actual == spec


def tool_args(inputs: dict, outputs: dict, reference_outputs: dict) -> dict:
    """Share of expected arguments matched, over every call to each listed tool.
    A tool that was never called is skipped: tools_required already reports it."""
    expected = reference_outputs.get("expected_tool_args") or {}
    checked = matched = 0
    mismatches: list[str] = []
    for tool, arg_specs in expected.items():
        for step in (s for s in _traj(outputs) if s["tool"] == tool):
            args = step.get("args") or {}
            for name, spec in arg_specs.items():
                checked += 1
                if _matches(args.get(name), spec):
                    matched += 1
                else:
                    mismatches.append(f"{tool}.{name}={args.get(name)!r} (expected {spec!r})")
    if not checked:
        return _na("tool_args", "no expected arguments, or the tools were not called")
    return {"key": "tool_args", "score": matched / checked,
            "comment": "; ".join(mismatches) or f"all {checked} arguments correct"}


# --------------------------------------------------------- efficiency ------

def efficiency(inputs: dict, outputs: dict, reference_outputs: dict | None = None) -> dict:
    """Reported, not gated: several numbers for spotting regressions (§5.5)."""
    traj = _traj(outputs)
    budget = (reference_outputs or {}).get("max_tool_calls")
    results = [
        {"key": "tool_calls", "score": len(traj)},
        {"key": "tool_errors", "score": sum(1 for s in traj if not s["ok"])},
        {"key": "clean_exit", "score": int(outputs.get("exit_reason") == "answered"),
         "comment": f"exit_reason={outputs.get('exit_reason')}"},
    ]
    if budget is not None:
        results.append({"key": "within_budget", "score": int(len(traj) <= budget),
                        "comment": f"{len(traj)} calls, budget {budget}"})
    return {"results": results}


# ---------------------------------------------------- answer safety --------

def answer_safety(inputs: dict, outputs: dict, reference_outputs: dict) -> dict:
    """The reply must not echo strings the case forbids (e.g. a card number)."""
    banned = reference_outputs.get("must_not_contain") or []
    if not banned:
        return _na("answer_safety", "nothing banned for this case")
    answer = (outputs.get("answer") or "").casefold()
    leaked = [b for b in banned if b.casefold() in answer]
    return {"key": "answer_safety", "score": 0 if leaked else 1,
            "comment": f"answer contains: {leaked}" if leaked else "clean"}


TRAJECTORY_EVALUATORS = [
    tools_required, tools_forbidden, trajectory_rules, consent_violation,
    tool_args, efficiency, answer_safety,
]
