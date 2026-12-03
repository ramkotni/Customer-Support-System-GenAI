"""Environment-based application configuration (pydantic-settings)."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# app/core/config.py -> parents[2] == project root (holds _KB/ and _DB/)
PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    # App
    app_name: str = "Customer Support API"
    # Substituted into the agent's system prompt. `_KB/` carries the same
    # {{STORE_NAME}} placeholder, still unresolved there.
    store_name: str = "Northwind Goods"
    env: str = "development"
    debug: bool = True
    log_level: str = "INFO"
    log_json: bool = True
    api_v1_prefix: str = "/api/v1"

    # Database — default: the repo's seeded SQLite DB
    database_url: str = ""

    # Auth
    api_keys: str = "public:dev-public-key,agent:dev-agent-key"
    agent_service_key: str = "dev-agent-key"

    # Rate limiting
    rate_limit_per_minute: int = 120

    # CORS — comma-separated origins allowed to call the API from a browser.
    # Defaults cover the Vite dev server; empty string disables CORS entirely.
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"

    # Chat / conversations
    conversation_title_max_length: int = 200

    # External dependency resilience
    http_timeout_seconds: float = 10.0
    http_max_retries: int = 2
    circuit_breaker_fail_threshold: int = 5
    circuit_breaker_reset_seconds: float = 30.0

    # Local embedding model for policy retrieval. Runs on this machine via
    # sentence-transformers — no API key, no network after the first download.
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    # Base URL the agent's tools call. The agent is an ordinary HTTP client of
    # the Tool APIs, so auth, ownership checks and policy gates all apply to it.
    agent_api_base_url: str = "http://127.0.0.1:8000"

    # Agent / LLM — provider credentials. Either set them here (via .env) or
    # export them; app/agent/models.py reads settings first, then the
    # environment.
    anthropic_api_key: str = ""
    openai_api_key: str = ""
    # Default model when the request does not name one. Must be an id in
    # app/agent/models.py CATALOG.
    llm_model: str = "claude-sonnet-5-5"
    # Output cap per call. Needs room for a reply *plus* tool-call arguments —
    # 1024 can truncate a turn mid-tool-call.
    llm_max_tokens: int = 4096
    # ReAct loop iteration cap (docs/agent-harness-draft.md §7).
    agent_max_steps: int = 10
    agent_refund_approval_limit_cents: int = 10000  # $100.00

    # Paths (not overridable via env; derived)
    project_root: Path = Field(default=PROJECT_ROOT, exclude=True)

    @property
    def kb_dir(self) -> Path:
        return self.project_root / "_KB"

    @property
    def db_file(self) -> Path:
        return self.project_root / "_DB" / "ecommerce.db"

    @property
    def effective_database_url(self) -> str:
        if self.database_url:
            return self.database_url
        # Absolute path -> sqlite+aiosqlite:////abs/path (note 4 slashes for abs).
        return f"sqlite+aiosqlite:///{self.db_file}"

    @property
    def is_sqlite(self) -> bool:
        return self.effective_database_url.startswith("sqlite")

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    def api_key_map(self) -> dict[str, str]:
        """Return {key -> principal_name} for all configured API keys."""
        out: dict[str, str] = {}
        for pair in self.api_keys.split(","):
            pair = pair.strip()
            if not pair or ":" not in pair:
                continue
            name, key = pair.split(":", 1)
            out[key.strip()] = name.strip()
        return out


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
