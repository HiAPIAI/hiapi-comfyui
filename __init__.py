"""HiAPI custom nodes for ComfyUI.

Two nodes, one async task API:
  * HiAPI Task            - submit a generation task and wait for its result
  * HiAPI Get Task Result - fetch a finished task by id
"""

from .py.hiapi_nodes import HiAPIGetTaskResult, HiAPITask

WEB_DIRECTORY = "./web"

NODE_CLASS_MAPPINGS = {
    "HiAPITask": HiAPITask,
    "HiAPIGetTaskResult": HiAPIGetTaskResult,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "HiAPITask": "HiAPI Task",
    "HiAPIGetTaskResult": "HiAPI Get Task Result",
}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]

# Both are optional niceties: a failure here must not stop ComfyUI from
# loading the nodes.
try:
    from .py import hiapi_catalog as _catalog

    _catalog.start_background_refresh()
except Exception:  # pragma: no cover - defensive
    pass

try:
    from .py.hiapi_routes import register_routes as _register_routes

    _register_routes()
except Exception:  # pragma: no cover - defensive
    pass
