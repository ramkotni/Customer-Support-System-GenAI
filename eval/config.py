"""Every name, path and model the evaluation uses, in one place.

Imported first by the other eval modules, because two settings must be in the
environment *before* the app is imported: the rate limit (an eval makes many
tool calls in a burst) and the log level (the app's JSON logs would bury the
eval's own output).
"""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

EVAL_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EVAL_DIR.parent

os.environ.setdefault("RATE_LIMIT_PER_MINUTE", "1000000")
os.environ.setdefault("LOG_LEVEL", "WARNING")
# The app reads .env through pydantic-settings, which does not export it. The
# LangSmith SDK reads only the real environment, so load .env here: a
# LANGSMITH_API_KEY in .env then works like the ANTHROPIC_API_KEY next to it.
load_dotenv(PROJECT_ROOT / ".env", override=False)

# ---------------------------------------------------------------- data ------
DATASET_PATH = EVAL_DIR / "dataset" / "golden_dataset.jsonl"
DATASET_NAME = "support-agent-golden"

# Generated per run, never committed (see .gitignore).
CACHE_DIR = EVAL_DIR / ".cache"
PRISTINE_DB = CACHE_DIR / "eval.db"      # rebuilt at the start of every run
RUN_DB = CACHE_DIR / "run.db"            # copy of PRISTINE_DB, reset per example
DECISION_LOG = CACHE_DIR / "decision-log.md"

# ---------------------------------------------------------------- models ----
#: The agent under test defaults to the app's own default (LLM_MODEL).
#: The judge is the strongest available model. It must be at least as capable
#: as the agent it grades.
JUDGE_MODEL = "claude-opus-5-5"

# ---------------------------------------------------------------- versions --
#: Bump when any file in eval/rubrics/ changes, so a score change can be traced
#: to a rubric change rather than an agent change.
RUBRIC_VERSION = "1.0"
