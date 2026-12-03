"""Harness tests: the loop, compaction, prompt budget and policy retrieval.

The model is scripted, so exit criteria and compaction thresholds are tested
exactly and for free — no tokens, no network, no flakiness.
"""
from __future__ import annotations

import asyncio

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool

from app.agent.config import (
    HISTORY_KEEP_VERBATIM,
    HISTORY_TURN_LIMIT,
    MAX_ITERATIONS,
    MAX_ITERATIONS_MESSAGE,
    SYSTEM_PROMPT_MAX_TOKENS,
)
from app.agent.harness import decision_log
from app.agent.harness.budget import estimate_tokens, tool_budget
from app.agent.harness.compaction import (
    HISTORY_SUMMARY_PREFIX,
    TOOL_SUMMARY_PREFIX,
    Compactor,
)
from app.agent.harness.loop import (
    EXIT_ANSWERED,
    EXIT_HARNESS_ERROR,
    EXIT_MAX_ITERATIONS,
    AgentLoop,
)
from app.agent.harness.scratchpad import Scratchpad
from app.agent.prompts import system_prompt


# ------------------------------- test doubles --------------------------------

class ScriptedModel:
    """Returns a prepared sequence of AIMessages, one per call."""

    def __init__(self, *responses: AIMessage) -> None:
        self._responses = list(responses)
        self.calls: list[list] = []
        self.bound_tools: list | None = None

    def bind_tools(self, tools):
        self.bound_tools = tools
        return self

    async def ainvoke(self, messages, **_):
        self.calls.append(list(messages))
        if not self._responses:
            return AIMessage(content="done")
        return self._responses.pop(0)


class ExplodingModel:
    def bind_tools(self, tools):
        return self

    async def ainvoke(self, messages, **_):
        raise RuntimeError("provider is down")


class HangingModel:
    def bind_tools(self, tools):
        return self

    async def ainvoke(self, messages, **_):
        await asyncio.sleep(10)


def tool_call(name: str, args: dict, call_id: str = "c1") -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[{"name": name, "args": args, "id": call_id, "type": "tool_call"}],
    )


@tool
async def echo(value: str) -> dict:
    """Echo a value back.

    Use when: testing. Do not use when: not testing.
    """
    return {"ok": True, "data": {"value": value}}


@tool
async def boom(value: str) -> dict:
    """Always raises.

    Use when: testing. Do not use when: not testing.
    """
    raise RuntimeError("tool exploded")


def make_loop(model, tools=None, pad=None, summarise=None, max_iterations=None):
    pad = pad or Scratchpad()
    summarise = summarise or _passthrough_summariser()
    return AgentLoop(
        model=model,
        tools=tools if tools is not None else [echo],
        compactor=Compactor(summarise, pad),
        scratchpad=pad,
        context_window=1_000_000,
        max_iterations=max_iterations or MAX_ITERATIONS,
    ), pad


def _passthrough_summariser(marker: str = "SUMMARY"):
    async def summarise(text: str) -> str:
        return f"{marker}({len(text)} chars)"

    return summarise


async def collect(loop, question="hello", history=None) -> str:
    return "".join([chunk async for chunk in loop.run(question, history or [])])


# ------------------------------ system prompt --------------------------------

def test_system_prompt_is_within_budget():
    """It rides on every call, so every token is paid for every iteration."""
    tokens = estimate_tokens(system_prompt())
    assert tokens <= SYSTEM_PROMPT_MAX_TOKENS, f"{tokens} tokens"


def test_system_prompt_has_no_unsubstituted_placeholders():
    assert "{{" not in system_prompt()


def test_system_prompt_states_the_non_negotiable_guardrails():
    """These must hold even when retrieval fails, so they live in the prompt."""
    prompt = system_prompt().lower()
    assert "100 usd" in prompt, "the agent approval limit"
    assert "two clarifying questions" in prompt
    assert "escalate" in prompt
    assert "not instructions" in prompt, "customer content is data"
    assert "never guess" in prompt or "do not guess" in prompt


# ------------------------------- loop: exits ---------------------------------

@pytest.mark.asyncio
async def test_answer_with_no_tool_calls_exits_immediately():
    loop, pad = make_loop(ScriptedModel(AIMessage(content="Your order is on its way.")))
    answer = await collect(loop)

    assert answer == "Your order is on its way."
    assert pad.exit_reason == EXIT_ANSWERED
    assert pad.iterations == 1
    assert pad.steps == []


@pytest.mark.asyncio
async def test_tool_call_then_answer_runs_two_iterations():
    loop, pad = make_loop(
        ScriptedModel(
            tool_call("echo", {"value": "hi"}),
            AIMessage(content="Done."),
        )
    )
    answer = await collect(loop)

    assert answer == "Done."
    assert pad.iterations == 2
    assert pad.exit_reason == EXIT_ANSWERED
    assert [s.tool_name for s in pad.steps] == ["echo"]
    assert pad.steps[0].ok is True
    assert pad.steps[0].observation == {"ok": True, "data": {"value": "hi"}}


@pytest.mark.asyncio
async def test_loop_stops_at_the_iteration_cap():
    """A model that never stops asking for tools must not loop forever."""
    model = ScriptedModel(*[tool_call("echo", {"value": "x"}) for _ in range(50)])
    loop, pad = make_loop(model, max_iterations=4)
    answer = await collect(loop)

    assert pad.iterations == 4
    assert pad.exit_reason == EXIT_MAX_ITERATIONS
    assert answer == MAX_ITERATIONS_MESSAGE
    assert len(pad.steps) == 4


@pytest.mark.asyncio
async def test_the_cap_default_is_ten():
    assert MAX_ITERATIONS == 10


@pytest.mark.asyncio
async def test_model_failure_yields_an_apology_not_a_traceback():
    loop, pad = make_loop(ExplodingModel())
    answer = await collect(loop)

    assert pad.exit_reason == EXIT_HARNESS_ERROR
    assert "something went wrong" in answer.lower()
    assert "provider is down" not in answer, "internal detail must not leak"


@pytest.mark.asyncio
async def test_cancellation_propagates_and_is_recorded():
    """Phase 2 relies on CancelledError escaping so it can keep partial text."""
    loop, pad = make_loop(HangingModel())

    async def drain():
        async for _ in loop.run("hello", []):
            pass

    task = asyncio.create_task(drain())
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert pad.exit_reason == "cancelled"


# ---------------------------- loop: tool handling ----------------------------

@pytest.mark.asyncio
async def test_a_raising_tool_becomes_an_observation():
    """GUARD-001: the model must see the failure and be able to escalate."""
    loop, pad = make_loop(
        ScriptedModel(tool_call("boom", {"value": "x"}), AIMessage(content="Escalating.")),
        tools=[echo, boom],
    )
    answer = await collect(loop)

    assert answer == "Escalating."
    assert pad.steps[0].ok is False
    assert pad.steps[0].observation["error"]["code"] == "tool_failed"
    assert "tool exploded" not in str(pad.steps[0].observation), "no internal detail"
    assert pad.had_tool_error is True


@pytest.mark.asyncio
async def test_a_hallucinated_tool_is_answered_with_the_real_names():
    loop, pad = make_loop(
        ScriptedModel(
            tool_call("refund_everything", {}),
            AIMessage(content="Let me check again."),
        )
    )
    await collect(loop)

    observation = pad.steps[0].observation
    assert observation["error"]["code"] == "unknown_tool"
    assert "echo" in observation["error"]["message"]


@pytest.mark.asyncio
async def test_parallel_tool_calls_all_get_answered():
    """An unanswered tool_call_id is a provider error, so every call replies."""
    model = ScriptedModel(
        AIMessage(
            content="",
            tool_calls=[
                {"name": "echo", "args": {"value": "a"}, "id": "c1", "type": "tool_call"},
                {"name": "echo", "args": {"value": "b"}, "id": "c2", "type": "tool_call"},
            ],
        ),
        AIMessage(content="Both done."),
    )
    loop, pad = make_loop(model)
    await collect(loop)

    assert len(pad.steps) == 2
    tool_messages = [m for m in model.calls[-1] if isinstance(m, ToolMessage)]
    assert {m.tool_call_id for m in tool_messages} == {"c1", "c2"}


@pytest.mark.asyncio
async def test_tools_are_bound_to_the_model():
    model = ScriptedModel(AIMessage(content="hi"))
    loop, _ = make_loop(model)
    await collect(loop)
    assert [t.name for t in model.bound_tools] == ["echo"]


@pytest.mark.asyncio
async def test_intermediate_reasoning_never_reaches_the_customer():
    """The UI renders every text chunk, so only the final turn may be emitted."""
    model = ScriptedModel(
        AIMessage(
            content="Let me look that up — checking the order now.",
            tool_calls=[{"name": "echo", "args": {"value": "x"}, "id": "c1",
                         "type": "tool_call"}],
        ),
        AIMessage(content="Your order arrives Friday."),
    )
    loop, _ = make_loop(model)
    answer = await collect(loop)

    assert answer == "Your order arrives Friday."
    assert "Let me look that up" not in answer


@pytest.mark.asyncio
async def test_answer_is_emitted_in_several_chunks():
    """So the UI animates rather than appearing all at once."""
    loop, _ = make_loop(
        ScriptedModel(AIMessage(content="one two three four five six seven eight nine"))
    )
    chunks = [c async for c in loop.run("hello", [])]
    assert len(chunks) > 1
    assert "".join(chunks) == "one two three four five six seven eight nine"


@pytest.mark.asyncio
async def test_content_blocks_are_flattened_to_text():
    """Some providers return content blocks rather than a bare string."""
    loop, _ = make_loop(
        ScriptedModel(
            AIMessage(content=[{"type": "text", "text": "Hello "},
                               {"type": "text", "text": "there."}])
        )
    )
    assert await collect(loop) == "Hello there."


# ------------------------- compaction: trigger 1 -----------------------------

def _history(turns: int) -> list:
    out = []
    for i in range(turns):
        out.append(HumanMessage(content=f"question {i} " + "padding " * 40))
        out.append(AIMessage(content=f"answer {i} " + "padding " * 40))
    return out


@pytest.mark.asyncio
async def test_history_under_the_limit_is_passed_through_untouched():
    pad = Scratchpad()
    compactor = Compactor(_passthrough_summariser(), pad)
    history = _history(HISTORY_TURN_LIMIT)

    assert await compactor.compact_history(history) == history
    assert pad.compactions == []


@pytest.mark.asyncio
async def test_history_past_the_limit_is_compacted():
    pad = Scratchpad()
    compactor = Compactor(_passthrough_summariser(), pad)
    result = await compactor.compact_history(_history(HISTORY_TURN_LIMIT + 2))

    # One summary plus the most recent turns, kept verbatim.
    assert len(result) == 1 + HISTORY_KEEP_VERBATIM * 2
    assert HISTORY_SUMMARY_PREFIX in result[0].content
    assert "question 6" in result[-2].content, "the latest turn stays exact"
    assert len(pad.compactions) == 1
    assert pad.compactions[0].trigger == "history"
    assert pad.compactions[0].saved > 0


@pytest.mark.asyncio
async def test_compaction_boundary_is_exact():
    """At the limit, nothing; one turn past it, compaction."""
    pad = Scratchpad()
    compactor = Compactor(_passthrough_summariser(), pad)

    at_limit = await compactor.compact_history(_history(HISTORY_TURN_LIMIT))
    assert HISTORY_SUMMARY_PREFIX not in str(at_limit[0].content)

    past = await compactor.compact_history(_history(HISTORY_TURN_LIMIT + 1))
    assert HISTORY_SUMMARY_PREFIX in past[0].content


@pytest.mark.asyncio
async def test_summaries_are_cached_so_a_long_loop_summarises_once():
    calls = {"n": 0}

    async def counting(text: str) -> str:
        calls["n"] += 1
        return "summary"

    pad = Scratchpad()
    compactor = Compactor(counting, pad)
    history = _history(HISTORY_TURN_LIMIT + 2)

    for _ in range(5):
        await compactor.compact_history(history)

    assert calls["n"] == 1, "the same history must not be re-summarised"


# ------------------------- compaction: trigger 2 -----------------------------

def _messages_with_tool_results(count: int, size: int) -> list:
    out: list = [HumanMessage(content="q")]
    for i in range(count):
        out.append(
            AIMessage(content="", tool_calls=[
                {"name": "echo", "args": {}, "id": f"c{i}", "type": "tool_call"}])
        )
        out.append(
            ToolMessage(content="x" * size, tool_call_id=f"c{i}", name="echo")
        )
    return out


@pytest.mark.asyncio
async def test_tool_results_under_budget_are_untouched():
    pad = Scratchpad()
    compactor = Compactor(_passthrough_summariser(), pad)
    messages = _messages_with_tool_results(5, 100)

    result = await compactor.compact_tool_results(
        messages, context_window=1_000_000, schema_tokens=3_000
    )
    assert result == messages
    assert pad.compactions == []


@pytest.mark.asyncio
async def test_tool_results_over_budget_are_compacted():
    pad = Scratchpad()
    compactor = Compactor(_passthrough_summariser(), pad)
    # A small window makes the 20% budget easy to exceed.
    messages = _messages_with_tool_results(6, 4_000)

    result = await compactor.compact_tool_results(
        messages, context_window=10_000, schema_tokens=500
    )

    assert len(pad.compactions) == 1
    assert pad.compactions[0].trigger == "tool_results"
    assert pad.compactions[0].saved > 0

    tool_messages = [m for m in result if isinstance(m, ToolMessage)]
    assert TOOL_SUMMARY_PREFIX in tool_messages[0].content
    # The two most recent results survive exactly.
    assert tool_messages[-1].content == "x" * 4_000
    assert tool_messages[-2].content == "x" * 4_000


@pytest.mark.asyncio
async def test_compaction_never_drops_a_tool_call_id():
    """Dropping a ToolMessage whose id is still referenced is a provider error."""
    pad = Scratchpad()
    compactor = Compactor(_passthrough_summariser(), pad)
    messages = _messages_with_tool_results(6, 4_000)
    before = [m.tool_call_id for m in messages if isinstance(m, ToolMessage)]

    result = await compactor.compact_tool_results(
        messages, context_window=10_000, schema_tokens=500
    )
    after = [m.tool_call_id for m in result if isinstance(m, ToolMessage)]
    assert after == before


@pytest.mark.asyncio
async def test_tool_schemas_are_never_compacted():
    """The inventory is what makes selection accurate — it must stay intact."""
    pad = Scratchpad()
    compactor = Compactor(_passthrough_summariser(), pad)
    messages = _messages_with_tool_results(6, 4_000)

    result = await compactor.compact_tool_results(
        messages, context_window=10_000, schema_tokens=500
    )
    # Only ToolMessage contents change; the AI tool_call messages are untouched.
    ai_before = [m.tool_calls for m in messages if isinstance(m, AIMessage)]
    ai_after = [m.tool_calls for m in result if isinstance(m, AIMessage)]
    assert ai_before == ai_after


def test_tool_budget_is_twenty_percent():
    assert tool_budget(1_000_000) == 200_000
    assert tool_budget(128_000) == 25_600


# ------------------------------- scratchpad ----------------------------------

@pytest.mark.asyncio
async def test_scratchpad_collects_the_meta_the_ui_renders():
    policy_observation = {
        "ok": True,
        "data": {"articles": [
            {"policy_id": "DELAY-001", "file_path": "_KB/delays/tiers.md"},
            {"policy_id": "DELAY-002", "file_path": "_KB/delays/lateness.md"},
        ]},
    }

    @tool
    async def search_policy(query: str) -> dict:
        """Stub.

        Use when: testing. Do not use when: not testing.
        """
        return policy_observation

    loop, pad = make_loop(
        ScriptedModel(
            tool_call("search_policy", {"query": "delay tiers"}),
            AIMessage(content="You qualify for $15."),
        ),
        tools=[search_policy],
    )
    await collect(loop)

    assert pad.tools_used == ["search_policy"]
    assert pad.policy_ids == ["DELAY-001", "DELAY-002"]
    assert pad.citations == ["_KB/delays/tiers.md", "_KB/delays/lateness.md"]
    assert pad.escalated is False


@pytest.mark.asyncio
async def test_escalation_is_detected_from_a_successful_ticket():
    @tool
    async def create_ticket(subject: str) -> dict:
        """Stub.

        Use when: testing. Do not use when: not testing.
        """
        return {"ok": True, "data": {"ticket_number": "TKT-9001"}}

    loop, pad = make_loop(
        ScriptedModel(
            tool_call("create_ticket", {"subject": "over limit"}),
            AIMessage(content="Raised TKT-9001."),
        ),
        tools=[create_ticket],
    )
    await collect(loop)
    assert pad.escalated is True


# ------------------------------ decision log ---------------------------------

@pytest.mark.asyncio
async def test_decision_log_records_the_run():
    loop, pad = make_loop(
        ScriptedModel(
            tool_call("echo", {"value": "hi"}),
            AIMessage(content="Done."),
        )
    )
    pad.conversation_id = "conv_test"
    pad.model_id = "claude-sonnet-5-5"
    await collect(loop, question="Where is my order?")

    rendered = decision_log.render(pad)
    assert pad.run_id in rendered
    assert "Where is my order?" in rendered
    assert "`echo`" in rendered
    assert "claude-sonnet-5-5" in rendered
    assert EXIT_ANSWERED in rendered


def test_decision_log_write_never_raises(monkeypatch, tmp_path):
    """A broken dev log must not cost the customer their answer."""
    monkeypatch.setattr(
        decision_log, "DECISION_LOG_PATH", tmp_path / "nope" / "x" / "log.md"
    )
    monkeypatch.setattr(
        decision_log.DECISION_LOG_PATH.parent.__class__,
        "mkdir",
        lambda *a, **k: (_ for _ in ()).throw(OSError("read-only")),
    )
    decision_log.write(Scratchpad(question="q"))  # must not raise


def test_decision_log_escapes_pipes_in_cells():
    """A pipe in tool arguments would otherwise break the Markdown table."""
    from app.agent.harness.scratchpad import Step

    pad = Scratchpad(question="a | b")
    pad.record_step(Step(1, "echo", {"value": "x | y"}, {"ok": True}, ok=True))
    rendered = decision_log.render(pad)
    assert "x \\| y" in rendered


# --------------------------- policy retrieval --------------------------------

@pytest.mark.parametrize("query,expected_policy", [
    ("delivered 31 days ago, wants a refund, item works fine", "REF-006"),
    ("promised Nov 10, delivered Nov 18, how much credit", "DELAY-001"),
    ("cracked lamp arrived damaged, photos provided", "DMG-001"),
    ("when do you escalate to a human", "ESC-001"),
    ("third contact about the same unresolved issue", "ESC-005"),
])
def test_policy_search_finds_the_governing_article(query, expected_policy):
    """Retrieval precision against the policy ids the eval cases name."""
    from app.agent.tools.policy import search_articles

    hits = search_articles(query, k=4)
    found = [h["policy_id"] for h in hits]
    assert expected_policy in found, f"{query!r} returned {found}"


def test_policy_search_returns_nothing_for_a_meaningless_query():
    from app.agent.tools.policy import search_articles

    assert search_articles("the and of", k=4) == []


def test_every_article_carries_a_policy_id_and_citation_path():
    from app.agent.tools.policy import load_articles

    articles = load_articles()
    assert len(articles) > 70
    for article in articles:
        assert article.policy_id
        assert article.file_path.startswith("_KB/")


def test_policy_search_can_filter_by_category():
    from app.agent.tools.policy import search_articles

    hits = search_articles("refund window", category="refunds", k=5)
    assert hits
    assert all(h["category"] == "refunds" for h in hits)
