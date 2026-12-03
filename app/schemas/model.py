"""Model-picker schemas — what the UI needs to offer a choice of model.

The whole catalogue is returned, not just the usable part, so the picker can
*show* a model it cannot use yet (greyed out, with the reason) instead of
hiding it. That is the honest thing for a project where keys arrive one
provider at a time: "GPT-4o — OPENAI_API_KEY is not set" teaches the operator
what to do, where a missing row teaches nothing.

Field names are camelCase on the wire, matching the conversation schemas.
"""
from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field
from pydantic.alias_generators import to_camel


class _CamelModel(BaseModel):
    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True)


class ModelOut(_CamelModel):
    """One row in the picker."""

    id: str = Field(..., examples=["claude-sonnet-5-5"])
    label: str = Field(..., examples=["Claude Sonnet 5.5"])
    provider: str = Field(..., examples=["anthropic"])
    context_window: int = Field(..., examples=[1_000_000])
    available: bool
    #: Why it cannot be used, when ``available`` is false. Shown in the picker.
    unavailable_reason: str | None = None


class ModelCatalogOut(_CamelModel):
    """Everything the picker needs in one request."""

    items: list[ModelOut]
    #: The id used when a question names no model. ``null`` if that model is
    #: itself unavailable, so the UI does not preselect something broken.
    default: str | None
    #: False when no model is usable at all — the backend is answering from the
    #: placeholder responder, and the UI should say so rather than imply an LLM.
    agent_enabled: bool
