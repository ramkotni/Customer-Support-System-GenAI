"""HTTP client the agent's tools call the Tool APIs through.

Two properties make the agent safe to reason about, and both live here.

**The agent is an ordinary API client.** It speaks HTTP to the same endpoints
any other client uses — it does not import the service layer or touch the
database. So the API's authentication, customer-ownership checks, policy gates
and rate limits all apply to it. Whatever the model asks for, the API is still
the thing that decides.

**Customer scope is injected, never model-controlled.** ``customer_id`` is a
constructor argument taken from the authenticated request, and no tool exposes
it as a parameter. The model cannot ask about another customer's order: it has
no way to express the request, and the API would answer 403 if it did.

Errors come back as data rather than exceptions. A 404 or a 409 is information
the model has to reason about — ``_KB/agent-guardrails.md`` (GUARD-001) requires
it to escalate rather than guess when a lookup fails — and a raised exception
would take that choice away from it.
"""
from __future__ import annotations

from typing import Any

import httpx

from app.core.config import settings
from app.core.logging import get_logger
from app.core.security import API_KEY_HEADER, CUSTOMER_ID_HEADER

logger = get_logger("app.agent.tools.client")

DEFAULT_TIMEOUT = 15.0


class ToolAPIClient:
    """A customer-scoped client for the Tool APIs."""

    def __init__(
        self,
        customer_id: int,
        *,
        base_url: str | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        timeout: float = DEFAULT_TIMEOUT,
    ) -> None:
        self.customer_id = customer_id
        self._prefix = settings.api_v1_prefix
        self._client = httpx.AsyncClient(
            base_url=base_url or settings.agent_api_base_url,
            transport=transport,
            timeout=timeout,
            headers={
                API_KEY_HEADER: settings.agent_service_key,
                CUSTOMER_ID_HEADER: str(customer_id),
            },
        )

    async def __aenter__(self) -> ToolAPIClient:
        return self

    async def __aexit__(self, *exc_info) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        await self._client.aclose()

    # ------------------------------ requests -------------------------------
    async def get(self, path: str, params: dict | None = None) -> dict[str, Any]:
        return await self._request("GET", path, params=params)

    async def post(self, path: str, body: dict | None = None) -> dict[str, Any]:
        return await self._request("POST", path, json=body)

    async def _request(self, method: str, path: str, **kwargs) -> dict[str, Any]:
        url = f"{self._prefix}{path}"
        try:
            response = await self._client.request(method, url, **kwargs)
        except httpx.HTTPError as exc:
            # Network-level failure: the model must see this and escalate, not
            # retry blindly or invent an answer.
            logger.warning("tool_api_unreachable",
                           extra={"path": url, "error": type(exc).__name__})
            return _error("api_unreachable",
                          "The support system could not be reached. Do not guess; "
                          "tell the customer and escalate.")

        if response.is_success:
            return _ok(_payload(response))

        return _ok_error(response)


# ------------------------------ result shapes -------------------------------
# Tools return plain dicts. A uniform shape means the model learns one pattern
# for "it worked" and one for "it did not", instead of guessing per tool.

def _payload(response: httpx.Response) -> Any:
    if not response.content:
        return None
    try:
        return response.json()
    except ValueError:
        return response.text


def _ok(data: Any) -> dict[str, Any]:
    return {"ok": True, "data": data}


def _error(code: str, message: str, details: Any = None) -> dict[str, Any]:
    out: dict[str, Any] = {"ok": False, "error": {"code": code, "message": message}}
    if details is not None:
        out["error"]["details"] = details
    return out


def _ok_error(response: httpx.Response) -> dict[str, Any]:
    """Translate the API's error envelope into the tool-result shape."""
    body = _payload(response)
    envelope = body.get("error") if isinstance(body, dict) else None
    if isinstance(envelope, dict):
        return _error(
            envelope.get("code", "api_error"),
            envelope.get("message", "The request failed."),
            envelope.get("details"),
        )
    return _error("api_error", f"The request failed with status {response.status_code}.")
