"""HTTP routes for the HiAPI ComfyUI frontend helpers.

- `GET  /hiapi/models`  – the model catalog the JS needs for params defaults
- `GET  /hiapi/config`  – whether an API key is configured (never the key)
- `POST /hiapi/config`  – save `{"api_key": "..."}` to user/hiapi/config.json
"""

from __future__ import annotations

import ipaddress
import logging
import os

from . import hiapi_catalog as catalog
from . import hiapi_config as config

LOGGER = logging.getLogger("hiapi.comfyui")

ENV_ALLOW_REMOTE = "HIAPI_ALLOW_REMOTE_CONFIG"
REMOTE_CONFIG_REFUSED = (
    "Saving a HiAPI key over the network is disabled, because this ComfyUI answers requests from "
    "other machines: whoever can open it could replace the key and spend its balance. Set "
    "HIAPI_API_KEY in the server's environment instead. If you really want remote writes, set "
    f"{ENV_ALLOW_REMOTE}=1 on the server (only behind your own authentication)."
)


def _is_loopback(remote):
    """True for 127.0.0.1, ::1 and IPv4-mapped loopback addresses."""
    if not remote:
        return False
    try:
        address = ipaddress.ip_address(str(remote).split("%")[0])
    except ValueError:
        return False
    if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped:
        address = address.ipv4_mapped
    return address.is_loopback


def may_write_config(remote, environ=None):
    """Key writes are local-only unless the operator opts in."""
    environ = os.environ if environ is None else environ
    if str(environ.get(ENV_ALLOW_REMOTE) or "").strip() in ("1", "true", "yes"):
        return True
    return _is_loopback(remote)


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
        if not may_write_config(getattr(request, "remote", None)):
            LOGGER.warning("[HiAPI] refused a key write from %s", getattr(request, "remote", "unknown"))
            return web.json_response({"error": REMOTE_CONFIG_REFUSED}, status=403)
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
