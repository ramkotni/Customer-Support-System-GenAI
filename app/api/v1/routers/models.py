"""Model catalogue — the one endpoint behind the UI's model picker.

    GET /models      which models exist, and which can answer right now

Read-only and cheap, so it needs no customer scope — only an API key, like
every other endpoint. It never returns a key, only whether one is configured.
"""
from __future__ import annotations

from fastapi import APIRouter

from app.agent import models as model_gateway
from app.api.deps import CurrentPrincipal
from app.schemas.model import ModelCatalogOut, ModelOut

router = APIRouter(prefix="/models", tags=["models"])


@router.get("", response_model=ModelCatalogOut,
            summary="List selectable models and their availability")
async def list_models(principal: CurrentPrincipal) -> ModelCatalogOut:
    # Authentication only — the catalogue is the same for every caller.
    del principal

    items = [
        ModelOut(
            id=spec.id,
            label=spec.label,
            provider=spec.provider,
            context_window=spec.context_window,
            available=model_gateway.unavailable_reason(spec) is None,
            unavailable_reason=model_gateway.unavailable_reason(spec),
        )
        for spec in model_gateway.CATALOG
    ]

    usable = {item.id for item in items if item.available}
    default = model_gateway.default_model_id()

    return ModelCatalogOut(
        items=items,
        default=default if default in usable else None,
        agent_enabled=bool(usable),
    )
