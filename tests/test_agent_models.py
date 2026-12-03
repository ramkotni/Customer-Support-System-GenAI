"""Model gateway tests.

No network: constructing a LangChain chat model does not call the provider, so
these run free and offline. What is under test is the gateway's actual job —
validating ids and reporting what is usable.
"""
from __future__ import annotations

import pytest

from app.agent import models
from app.core.exceptions import ValidationError


@pytest.fixture
def anthropic_key(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    return "test-key"


@pytest.fixture
def anthropic_key_in_settings(monkeypatch, no_keys):
    """A key configured in .env only — nothing exported to the environment."""
    from app.core.config import settings

    monkeypatch.setattr(settings, "anthropic_api_key", "key-from-dotenv")
    return "key-from-dotenv"


@pytest.fixture
def no_keys(monkeypatch):
    """No credentials from either source — environment or settings."""
    from app.core.config import settings

    for spec in models.CATALOG:
        monkeypatch.delenv(spec.api_key_env, raising=False)
        monkeypatch.setattr(settings, spec.api_key_env.lower(), "", raising=False)


# ------------------------------- catalogue ---------------------------------

def test_catalogue_is_well_formed():
    assert models.CATALOG, "the catalogue must not be empty"
    ids = [s.id for s in models.CATALOG]
    assert len(ids) == len(set(ids)), "model ids must be unique"
    for spec in models.CATALOG:
        assert spec.context_window > 0
        assert spec.provider in models._PROVIDER_PACKAGES, (
            f"{spec.id} names provider '{spec.provider}' with no package mapping"
        )
        assert spec.api_key_env.isupper()
        assert spec.label


def test_default_model_is_in_the_catalogue():
    """A default that isn't selectable would fail on the first request."""
    assert models.get_spec(models.default_model_id()).id == models.default_model_id()


def test_claude_context_windows_are_current():
    """Current Claude models are 1M, not the 200k of earlier generations.

    Every harness budget is a share of this number, so a stale value here
    silently mis-sizes compaction thresholds.
    """
    for spec in models.CATALOG:
        if spec.provider == "anthropic":
            assert spec.context_window == 1_000_000, spec.id


# -------------------------------- lookup -----------------------------------

def test_unknown_model_is_a_422_listing_the_valid_ids():
    with pytest.raises(ValidationError) as exc:
        models.get_spec("gpt-9-ultra")
    assert exc.value.code == "unknown_model"
    assert exc.value.status_code == 422
    assert "claude-sonnet-5-5" in exc.value.details["allowed"]


def test_resolve_falls_back_to_the_default(anthropic_key):
    assert models.resolve(None).id == models.default_model_id()
    assert models.resolve("").id == models.default_model_id()


def test_resolve_accepts_a_named_model(anthropic_key):
    assert models.resolve("claude-haiku-5-5").id == "claude-haiku-5-5"


def test_resolve_rejects_a_model_whose_key_is_missing(no_keys):
    """A known model with no API key is unavailable, and says which key."""
    with pytest.raises(ValidationError) as exc:
        models.resolve("claude-sonnet-5-5")
    assert exc.value.code == "model_unavailable"
    assert "ANTHROPIC_API_KEY" in exc.value.message


def test_resolve_still_rejects_an_unknown_id_before_checking_keys(no_keys):
    with pytest.raises(ValidationError) as exc:
        models.resolve("not-a-model")
    assert exc.value.code == "unknown_model"


# ------------------------------ availability --------------------------------

def test_available_models_requires_a_key(no_keys, anthropic_key):
    """Only Anthropic has a key here, so only Anthropic models are offered."""
    available = {s.id for s in models.available_models()}
    assert "claude-sonnet-5-5" in available
    assert "gpt-4o" not in available


def test_available_models_is_empty_without_keys(no_keys):
    assert models.available_models() == []


def test_available_models_requires_the_provider_package(monkeypatch, anthropic_key):
    """A key alone is not enough — the provider package must be installed."""
    monkeypatch.setattr(models, "_PROVIDER_PACKAGES",
                        {**models._PROVIDER_PACKAGES, "anthropic": "not_a_real_package"})
    assert models.available_models() == []
    with pytest.raises(ValidationError) as exc:
        models.resolve("claude-sonnet-5-5")
    assert exc.value.code == "model_unavailable"
    assert "provider package" in exc.value.message


# ------------------------------- the gateway --------------------------------

def test_gateway_returns_a_bound_ready_chat_model(anthropic_key):
    from langchain_core.language_models import BaseChatModel

    model = models.get_chat_model("claude-sonnet-5-5")
    assert isinstance(model, BaseChatModel)
    assert hasattr(model, "bind_tools"), "the harness binds tools to this"


def test_gateway_routes_to_the_requested_provider(anthropic_key, monkeypatch):
    """The point of a gateway: the id picks the provider, not a hardcoded one."""
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")

    anthropic_model = models.get_chat_model("claude-sonnet-5-5")
    openai_model = models.get_chat_model("gpt-4o")

    assert type(anthropic_model).__name__ == "ChatAnthropic"
    assert type(openai_model).__name__ == "ChatOpenAI"


def test_gateway_does_not_send_sampling_parameters(anthropic_key):
    """Current Claude models reject temperature/top_p/top_k with a 400.

    Asserted on the model's own fields rather than a serialised payload, so the
    test fails if a default is ever introduced.
    """
    model = models.get_chat_model("claude-sonnet-5-5")
    assert model.temperature is None, "temperature must stay unset"
    assert model.top_p is None, "top_p must stay unset"
    assert model.top_k is None, "top_k must stay unset"


def test_gateway_targets_the_requested_model_id(anthropic_key):
    """The provider must receive the exact catalogue id, unsuffixed."""
    model = models.get_chat_model("claude-haiku-5-5")
    assert model.model == "claude-haiku-5-5"


def test_gateway_passes_max_tokens_from_settings(anthropic_key):
    from app.core.config import settings

    model = models.get_chat_model("claude-sonnet-5-5")
    assert getattr(model, "max_tokens", None) == settings.llm_max_tokens


def test_gateway_overrides_win(anthropic_key):
    model = models.get_chat_model("claude-sonnet-5-5", max_tokens=321)
    assert getattr(model, "max_tokens", None) == 321


def test_gateway_rejects_an_unknown_model_before_touching_a_provider(anthropic_key):
    with pytest.raises(ValidationError):
        models.get_chat_model("llama-99")


# ------------------------- credentials from .env ----------------------------
# pydantic-settings loads .env into `settings` but does NOT export it to
# os.environ, so a key configured there must still work end to end.

def test_a_key_in_settings_alone_makes_a_model_available(anthropic_key_in_settings):
    available = {s.id for s in models.available_models()}
    assert "claude-sonnet-5-5" in available, (
        "a key set in .env must count as configured"
    )


def test_a_key_in_settings_alone_resolves(anthropic_key_in_settings):
    assert models.resolve("claude-sonnet-5-5").id == "claude-sonnet-5-5"


def test_a_key_in_settings_alone_reaches_the_provider(anthropic_key_in_settings):
    """The key must be handed to the client, not left to an env lookup."""
    model = models.get_chat_model("claude-sonnet-5-5")
    secret = model.anthropic_api_key
    actual = secret.get_secret_value() if hasattr(secret, "get_secret_value") else secret
    assert actual == anthropic_key_in_settings


def test_settings_key_wins_over_the_environment(monkeypatch):
    from app.core.config import settings

    monkeypatch.setenv("ANTHROPIC_API_KEY", "from-env")
    monkeypatch.setattr(settings, "anthropic_api_key", "from-settings")
    assert models.get_spec("claude-sonnet-5-5").api_key == "from-settings"


def test_environment_is_used_when_settings_is_empty(monkeypatch):
    from app.core.config import settings

    monkeypatch.setattr(settings, "anthropic_api_key", "")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "from-env")
    assert models.get_spec("claude-sonnet-5-5").api_key == "from-env"
