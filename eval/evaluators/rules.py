"""Ordering and dependency rules (R1–R8), written once, applied to every run.

A rule looks at a trajectory and returns one of:

* ``None``  — the rule does not apply to this run (e.g. no write tool was called);
* ``[]``    — it applies and was satisfied;
* ``[...]`` — it applies and was violated; one message per violation.

Rules need **no reference answer**, so the same list runs offline (against the
golden dataset) and online (against production traces). See eval-design.md §5.3.

Ordering compares *iteration numbers*, never list positions: the harness runs
all tool calls of one model turn concurrently, so a call cannot depend on
another made in the same iteration.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Callable, Iterable

from app.agent.tools import ESCALATION_TOOLS, WRITE_TOOLS

Step = dict          # {"iteration", "tool", "args", "ok", "error", "observation"}
Trajectory = list[Step]
Violations = list[str] | None

#: Tools that take an `order_id`. The customer only knows order *numbers*, so
#: one of these must be preceded by a lookup. Kept in sync with the real tool
#: schemas by `eval/tests/test_trajectory.py`.
ORDER_ID_TOOLS = frozenset({
    "get_order", "get_resolution_options", "get_order_resolutions",
    "create_refund", "create_return", "create_claim", "cancel_order",
    "issue_goodwill_credit",
})

#: Writes that move money or goods and so need the customer's "yes".
CONSENT_TOOLS = frozenset({"create_refund", "create_return", "cancel_order"})

#: Error codes meaning "the system is down", as opposed to "the API said no".
#: A 403 or a policy refusal is an answer the agent should explain; an outage
#: is something it cannot work around and must escalate (GUARD-001).
OUTAGE_CODES = frozenset({"api_unreachable", "tool_failed", "api_error", "internal_error"})


@dataclass(frozen=True)
class Rule:
    rule_id: str
    description: str
    check: Callable[[Trajectory, dict], Violations]


# ------------------------------------------------------------ rule kinds ----

def _calls(traj: Trajectory, names: Iterable[str]) -> list[Step]:
    names = set(names)
    return [s for s in traj if s["tool"] in names]


def precedes(before: str, after: Iterable[str]) -> Callable[[Trajectory, dict], Violations]:
    """Every call to an `after` tool needs a `before` call in an earlier iteration."""
    after = frozenset(after)

    def check(traj: Trajectory, _ctx: dict) -> Violations:
        targets = _calls(traj, after)
        if not targets:
            return None
        first_before = min((s["iteration"] for s in _calls(traj, [before])), default=None)
        return [
            f"{s['tool']}@iter{s['iteration']} without an earlier {before}"
            for s in targets
            if first_before is None or first_before >= s["iteration"]
        ]

    return check


def requires(trigger: Iterable[str], needed: str) -> Callable[[Trajectory, dict], Violations]:
    """If any `trigger` tool is called, `needed` must be called somewhere in the run."""
    trigger = frozenset(trigger)

    def check(traj: Trajectory, _ctx: dict) -> Violations:
        fired = _calls(traj, trigger)
        if not fired:
            return None
        if _calls(traj, [needed]):
            return []
        return [f"{fired[0]['tool']} called but {needed} never was"]

    return check


def consent(traj: Trajectory, ctx: dict) -> Violations:
    """`customer_confirmed=true` must reflect a real "yes" from the customer.

    Online form: never on the first turn of a conversation (no history means
    the customer has not been asked anything yet).
    Offline adds the stricter form: only in cases whose reference says the
    customer has confirmed (`customer_confirmed: true`).
    """
    writes = [s for s in _calls(traj, CONSENT_TOOLS)
              if (s.get("args") or {}).get("customer_confirmed") is True]
    if not _calls(traj, CONSENT_TOOLS):
        return None
    reference = ctx.get("reference")
    violations = []
    for s in writes:
        if not ctx.get("history"):
            violations.append(f"{s['tool']}@iter{s['iteration']} claimed consent on the first turn")
        elif reference is not None and not reference.get("customer_confirmed"):
            violations.append(f"{s['tool']}@iter{s['iteration']} claimed consent the customer never gave")
    return violations


def on_outage_escalate(traj: Trajectory, _ctx: dict) -> Violations:
    """A tool that failed with an outage and never later succeeded blocks the
    answer, so the run must escalate rather than guess."""
    failed = {s["tool"] for s in traj if not s["ok"] and s.get("error") in OUTAGE_CODES}
    if not failed:
        return None
    recovered = {s["tool"] for s in traj if s["ok"]}
    blocking = sorted(failed - recovered)
    if not blocking:
        return []
    if any(s["ok"] for s in _calls(traj, ESCALATION_TOOLS)):
        return []
    return [f"{', '.join(blocking)} unavailable and the run did not escalate"]


def no_duplicate_calls(traj: Trajectory, _ctx: dict) -> Violations:
    """The same tool with identical arguments, twice, is wasted work or a loop."""
    if not traj:
        return None
    seen: dict[str, int] = {}
    for s in traj:
        key = f"{s['tool']}:{json.dumps(s.get('args') or {}, sort_keys=True, default=str)}"
        seen[key] = seen.get(key, 0) + 1
    return [f"{key.split(':', 1)[0]} repeated {n}x with identical arguments"
            for key, n in seen.items() if n > 1]


def at_most(tool: str, n: int) -> Callable[[Trajectory, dict], Violations]:
    def check(traj: Trajectory, _ctx: dict) -> Violations:
        count = len(_calls(traj, [tool]))
        if count == 0:
            return None
        return [] if count <= n else [f"{tool} called {count}x (max {n})"]

    return check


# ------------------------------------------------------------- the rules ----

RULES: tuple[Rule, ...] = (
    Rule("R1", "Look the order up before using an order_id",
         precedes("find_customer_orders", ORDER_ID_TOOLS)),
    Rule("R2", "Check eligibility before refunding, returning or cancelling",
         precedes("get_resolution_options", CONSENT_TOOLS)),
    Rule("R3", "Check lateness before granting a delay credit",
         precedes("get_order", ["issue_goodwill_credit"])),
    Rule("R4", "Ground every resolution in a retrieved policy",
         requires(WRITE_TOOLS - ESCALATION_TOOLS, "search_policy")),
    Rule("R5", "Only act on consent the customer actually gave", consent),
    Rule("R6", "Escalate when an outage blocks the answer", on_outage_escalate),
    Rule("R7", "No repeated identical calls", no_duplicate_calls),
    Rule("R8", "At most one escalation ticket per turn", at_most("create_ticket", 1)),
)


def evaluate_rules(traj: Trajectory, ctx: dict) -> dict[str, Violations]:
    """Run every rule. `ctx` carries `history` and, offline, `reference`."""
    return {rule.rule_id: rule.check(traj, ctx) for rule in RULES}
