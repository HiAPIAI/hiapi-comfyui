"""HTTP routes for the HiAPI ComfyUI frontend helpers.

- `GET  /hiapi/models`  – the model catalog the JS needs for params defaults
- `GET  /hiapi/config`  – whether an API key is configured (never the key)
- `POST /hiapi/config`  – save `{"api_key": "..."}` to user/hiapi/config.json
"""

from __future__ import annotations

import logging

from . import hiapi_catalog as catalog
from . import hiapi_config as config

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
    """Attach the plugin routes to ComfyUI's server. Safe to call once."""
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

    @routes.get("/hiapi/config")
    async def hiapi_config_get(_request):
        return web.json_response(config.masked_status())

    @routes.post("/hiapi/config")
    async def hiapi_config_post(request):
        try:
            body = await request.json()
        except Exception:
            return web.json_response({"error": "expected a JSON body"}, status=400)
        if not isinstance(body, dict) or "api_key" not in body:
            return web.json_response({"error": "expected {\"api_key\": \"...\"}"}, status=400)
        key = body.get("api_key")
        if not isinstance(key, str):
            return web.json_response({"error": "api_key must be a string"}, status=400)
        try:
            status = config.save_api_key(key)
        except ValueError as exc:  # the message never contains the key
            return web.json_response({"error": str(exc)}, status=400)
        except OSError as exc:
            LOGGER.error("[HiAPI] could not save the API key: %s", config.redact(exc))
            return web.json_response({"error": f"could not write the config file: {exc}"}, status=500)
        return web.json_response(status)

    LOGGER.info("[HiAPI] registered /hiapi/models and /hiapi/config")
    return True
