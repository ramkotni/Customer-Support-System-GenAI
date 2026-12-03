"""Harness tuning: budgets, thresholds and paths.

Every number the harness behaves by lives here, so the design is readable in
one screen and changeable without hunting through the loop.
"""
from __future__ import annotations

from pathlib import Path

from app.core.config import settings

AGENT_DIR = Path(__file__).resolve().parent

# ------------------------------ system prompt ------------------------------
SYSTEM_PROMPT_PATH = AGENT_DIR / "prompts" / "system.md"
COMPACTION_PROMPT_PATH = AGENT_DIR / "prompts" / "compaction.md"

# Bumped by hand when system.md changes; recorded in the decision log so a
# behaviour change can be traced to a prompt version.
PROMPT_VERSION = "1.0"

# The prompt rides on every LLM call. The brief asks for <0.5% of the context
# window; that is model-dependent (5,000 tokens on a 1M model, 640 on a 128k
# one), so the budget is fixed in absolute terms instead and asserted in tests.
SYSTEM_PROMPT_MAX_TOKENS = 1_000

# --------------------------------- the loop --------------------------------
# Reason -> act -> observe, at most this many times. Past it the harness stops
# and says so rather than looping forever.
MAX_ITERATIONS = settings.agent_max_steps

# ------------------------- compaction (context engineering) ----------------
# Trigger 1 — chat history depth.
HISTORY_TURN_LIMIT = 5          # compact once a conversation is deeper than this
HISTORY_KEEP_VERBATIM = 2       # most recent turns always passed through exactly

# Trigger 2 — tool-result volume, as a share of the model's context window.
# Tool *schemas* are never compacted: the inventory is what lets the model pick
# the right tool, so shrinking it trades accuracy for the wrong saving.
TOOL_BUDGET_SHARE = 0.20
TOOL_KEEP_VERBATIM = 2          # most recent tool results passed through exactly

# ------------------------------ retrieval (RAG) ----------------------------
# Persisted Chroma index over `_KB`. Derived data: delete it and re-run the
# ingestion pipeline to rebuild.
VECTOR_STORE_DIR = settings.project_root / "var" / "chroma"
VECTOR_COLLECTION = "kb_policies"

# Articles returned per search by default, chosen by measurement against the
# 24 cases in `_KB/_eval/evaluation-cases.md` plus 5 paraphrase probes:
#
#   k=3  23/29      k=4  24/29      k=6  25/29      k=8  26/29
#
# Six costs roughly 1,400 tokens of excerpt — negligible against the ~10% of
# the context window budgeted for retrieved policy — and k=8's extra case is
# not worth handing the model two more articles to choose between.
RETRIEVAL_K = 6

# Vector hits further than this (Chroma cosine distance) are treated as noise.
# Embedding similarity always ranks *something*, so without a floor a nonsense
# query returns arbitrary policy — worse than returning nothing, because the
# agent might cite it.
#
# Measured on the built index: genuine queries land at 0.73–1.31, nonsense
# ("xylophone quantum banana") at 1.75–1.80. 1.6 sits in the gap, deliberately
# nearer the noise end — a weak-but-correct article still beats the agent
# answering from memory, which the guardrails forbid outright.
#
# This number is tied to the embedding model; re-measure if it changes.
RETRIEVAL_MAX_DISTANCE = 1.6


# -------------------------------- decision log -----------------------------
DECISION_LOG_PATH = settings.project_root / "logs" / "decision-log.md"

# ------------------------------- user-facing text --------------------------
# Shown when the loop hits MAX_ITERATIONS: better than silence or a truncated
# half-thought.
MAX_ITERATIONS_MESSAGE = (
    "I'm sorry — I wasn't able to resolve this myself. I've recorded what I "
    "found so a colleague can pick it up. Would you like me to raise a ticket "
    "so someone contacts you directly?"
)

# Shown when the harness itself fails (model unreachable, bad configuration).
HARNESS_ERROR_MESSAGE = (
    "I'm sorry — something went wrong on my side and I couldn't finish that. "
    "Please try again, and if it keeps happening I can put you through to a "
    "colleague."
)
