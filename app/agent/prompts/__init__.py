"""Prompt loading.

Prompts live as Markdown files rather than Python string literals so they can
be read and reviewed as prose — they are the main thing that determines how the
agent behaves.
"""
from __future__ import annotations

from functools import lru_cache

from app.agent.config import COMPACTION_PROMPT_PATH, SYSTEM_PROMPT_PATH
from app.core.config import settings


@lru_cache(maxsize=1)
def system_prompt() -> str:
    """The agent's system prompt, with placeholders substituted."""
    text = SYSTEM_PROMPT_PATH.read_text(encoding="utf-8").strip()
    return text.replace("{{STORE_NAME}}", settings.store_name)


@lru_cache(maxsize=1)
def compaction_prompt() -> str:
    """Instructions for the summariser used by context compaction."""
    return COMPACTION_PROMPT_PATH.read_text(encoding="utf-8").strip()
