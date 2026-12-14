"""HTTP routes for the HiAPI ComfyUI frontend helpers (read-only)."""

from __future__ import annotations

import logging

from . import hiapi_catalog as catalog

LOGGER = logging.getLogger("hiapi.comfyui")


def _model_payload(model):
    fields = []
    for field in model.get("input") or []:
        fields.append(
            {
                "name": field.get("name"),
                "type": field.get("type"),
                "required": bool(field.get("required")),
                "enum": field.get("enum"),
                "default": field.get("default"),
            }
        )
    return {
        "id": model.get("id"),
        "title": model.get("title"),
        "category": model.get("category"),
        "pricing": model.get("pricing"),
        "fields": fields,
        "defaults": catalog.default_params(model.get("id")),
        "image_field": catalog.image_field(model.get("id")),
        "required": catalog.required_fields(model.get("id")),
    }


def register_routes():
    """Attach GET /hiapi/models to ComfyUI's server. Safe to call once."""
    try:
        from aiohttp import web
        from server import PromptServer
    except Exception as exc:  # not running inside ComfyUI (unit tests, tooling)
        LOGGER.debug("[HiAPI] no ComfyUI server to register routes on: %s", exc)
        return False

    routes = PromptServer.instance.routes

    @routes.get("/hiapi/models")
    async def hiapi_models(_request):
        catalog_now = catalog.load_catalog()
        models = [_model_payload(model) for model in catalog.selectable_models(catalog_now)]
        return web.json_response({"source": catalog.catalog_source(), "models": models})

    LOGGER.info("[HiAPI] registered GET /hiapi/models")
    return True
