"""Model gateway — routes a requested model id to a provider.

The agent is a model plus a harness. This module is the *model* half: a thin
router, not an abstraction layer. The caller names a model; it hands back a
ready LangChain chat model.

LangChain's ``init_chat_model`` already does the provider-switching, so the
gateway only adds what LangChain cannot know:

  * **which models we allow** — a requested id is validated against the
    catalogue below and never passed to a provider raw, so a bad id is a clean
    422 rather than a 500 from inside a vendor SDK;
  * **each model's context window** — every budget in the harness (system
    prompt, tool results, chat history) is a share of this number;
  * **what is actually usable right now** — a model counts as available only if
    its API key is set *and* its provider package is installed, so the UI never
    offers a model that cannot answer.

Adding a model is one line in ``CATALOG``. Adding a provider is one line there
plus one in ``_PROVIDER_PACKAGES`` and a ``uv add`` of its LangChain package.
"""
from __future__ import annotations

import importlib.util
import os
from dataclasses import dataclass

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel

from app.core.config import settings
from app.core.exceptions import ValidationError
from app.core.logging import get_logger

logger = get_logger("app.agent.models")


@dataclass(frozen=True)
class ModelSpec:
    """One selectable model."""

    id: str                 # public id; what the frontend sends
    provider: str           # LangChain `model_provider`
    context_window: int     # total tokens in/out — drives every harness budget
    api_key_env: str        # env var holding this provider's key
    label: str              # human-readable, for the picker

    @property
    def api_key(self) -> str:
        """This provider's key, from settings or the environment.

        Both sources matter. ``.env`` is how this project configures secrets,
        and pydantic-settings loads it into ``settings`` **without** exporting
        it to ``os.environ`` — so a key in ``.env`` is invisible to both a bare
        ``os.environ`` check and LangChain's own key lookup. Settings win;
        the environment is the fallback for an exported key.
        """
        from_settings = getattr(settings, self.api_key_env.lower(), "")
        return from_settings or os.environ.get(self.api_key_env, "")

    @property
    def configured(self) -> bool:
        """True when this model's API key is available from either source."""
        return bool(self.api_key)


# ---------------------------------------------------------------------------
# Catalogue
#
# Claude context windows and ids verified 2026-11-03. Note these are 1M, not
# the 200k of earlier generations — the harness budgets are percentages, so
# they scale, but the absolute numbers here must be right.
#
# Only models whose ids I can state with confidence are listed. To add another
# (a newer OpenAI model, a Gemini model), append a row — nothing else changes.
# ---------------------------------------------------------------------------
CATALOG: tuple[ModelSpec, ...] = (
    ModelSpec("claude-opus-5-5",   "anthropic", 1_000_000, "ANTHROPIC_API_KEY", "Claude Opus 5.5"),
    ModelSpec("claude-sonnet-5-5", "anthropic", 1_000_000, "ANTHROPIC_API_KEY", "Claude Sonnet 5.5"),
    ModelSpec("claude-haiku-5-5",  "anthropic", 1_000_000, "ANTHROPIC_API_KEY", "Claude Haiku 5.5"),
    ModelSpec("gpt-4o",            "openai",      128_000, "OPENAI_API_KEY",    "GPT-4o"),
    ModelSpec("gpt-4o-mini",       "openai",      128_000, "OPENAI_API_KEY",    "GPT-4o mini"),
)

# provider -> the LangChain package that must be importable to use it
_PROVIDER_PACKAGES: dict[str, str] = {
    "anthropic": "langchain_anthropic",
    "openai": "langchain_openai",
    "google_genai": "langchain_google_genai",
}

_BY_ID: dict[str, ModelSpec] = {spec.id: spec for spec in CATALOG}


def provider_installed(provider: str) -> bool:
    """True when the LangChain package for ``provider`` can be imported."""
    package = _PROVIDER_PACKAGES.get(provider)
    if package is None:
        return False
    return importlib.util.find_spec(package) is not None


def unavailable_reason(spec: ModelSpec) -> str | None:
    """Why ``spec`` cannot serve a request, or ``None`` when it can.

    One place decides availability, so the picker endpoint, ``available_models``
    and ``resolve`` can never disagree about which models are usable.
    """
    if not spec.configured:
        return f"{spec.api_key_env} is not set"
    if not provider_installed(spec.provider):
        return f"the {spec.provider} provider package is not installed"
    return None


# ------------------------------- lookup ------------------------------------

def default_model_id() -> str:
    """The model used when the caller does not name one (``LLM_MODEL``)."""
    return settings.llm_model


def get_spec(model_id: str) -> ModelSpec:
    """Look up a model by id, or raise a 422 naming the valid ids."""
    spec = _BY_ID.get(model_id)
    if spec is None:
        raise ValidationError(
            f"Unknown model '{model_id}'.",
            code="unknown_model",
            details={"allowed": [s.id for s in CATALOG]},
        )
    return spec


def available_models() -> list[ModelSpec]:
    """Models that can actually serve a request right now.

    Filters the catalogue down to models whose API key is set and whose
    provider package is installed — so the picker only ever offers models that
    will work, rather than failing at the first call.
    """
    return [s for s in CATALOG if unavailable_reason(s) is None]


def resolve(model_id: str | None) -> ModelSpec:
    """Validate a requested model, falling back to the configured default.

    Raises 422 ``unknown_model`` for an id outside the catalogue, and 422
    ``model_unavailable`` for a known model whose key or provider package is
    missing — the second is a deployment problem, not a client mistake, so it
    says which one is wrong.
    """
    spec = get_spec(model_id or default_model_id())

    reason = unavailable_reason(spec)
    if reason is not None:
        raise ValidationError(
            f"Model '{spec.id}' is not available: {reason}.",
            code="model_unavailable",
            details={"available": [s.id for s in available_models()]},
        )
    return spec


# ------------------------------- the gateway --------------------------------

def get_chat_model(model_id: str | None = None, **overrides) -> BaseChatModel:
    """Return a chat model for ``model_id``, ready for ``.bind_tools()``.

    This is the whole gateway: one call, any provider.

    Note on sampling parameters: ``temperature`` / ``top_p`` are deliberately
    not set. Current Claude models reject them (HTTP 400), and the harness wants
    deterministic-as-possible tool selection anyway, so the provider default is
    the right choice. Pass one explicitly in ``overrides`` only for a model you
    know accepts it.
    """
    spec = resolve(model_id)

    # The key is passed explicitly rather than left to LangChain's env lookup,
    # so a key configured only in .env works (see ModelSpec.api_key).
    kwargs: dict = {
        "api_key": spec.api_key,
        "max_tokens": settings.llm_max_tokens,
        **overrides,
    }

    logger.info("chat_model_initialised",
                extra={"model": spec.id, "provider": spec.provider,
                       "context_window": spec.context_window})

    return init_chat_model(spec.id, model_provider=spec.provider, **kwargs)
