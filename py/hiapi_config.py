"""Where the HiAPI API key lives.

Never in a workflow: the key comes from the HIAPI_API_KEY environment variable
or from a small file the plugin owns (`ComfyUI/user/hiapi/config.json`, mode
0600). Workflows and generated media therefore carry no credential.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

LOGGER = logging.getLogger("hiapi.comfyui")

ENV_API_KEY = "HIAPI_API_KEY"
CONFIG_DIRNAME = "hiapi"
CONFIG_FILENAME = "config.json"
FILE_MODE = 0o600


def config_path():
    """`ComfyUI/user/hiapi/config.json` when running inside ComfyUI."""
    try:
        import folder_paths  # provided by ComfyUI

        base = Path(folder_paths.get_user_directory()) / CONFIG_DIRNAME
    except Exception:
        base = Path(__file__).resolve().parent.parent / ".cache"
    return base / CONFIG_FILENAME


def load_config():
    path = config_path()
    try:
        if not path.is_file():
            return {}
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError) as exc:
        LOGGER.warning("[HiAPI] could not read %s: %s", path, exc)
        return {}


def stored_api_key():
    return str(load_config().get("api_key") or "").strip()


def save_api_key(api_key):
    """Write the key with 0600 permissions. Returns the masked status."""
    key = str(api_key or "").strip()
    path = config_path()
    if not key:
        clear_api_key()
        return masked_status()
    path.parent.mkdir(parents=True, exist_ok=True)
    config = load_config()
    config["api_key"] = key
    tmp = path.with_suffix(".tmp")
    # Create with the final mode first: a 0644 window would leak the key.
    descriptor = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, FILE_MODE)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(config, handle, indent=2)
            handle.write("\n")
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    os.chmod(tmp, FILE_MODE)
    os.replace(tmp, path)
    os.chmod(path, FILE_MODE)
    LOGGER.info("[HiAPI] API key saved to %s", path)
    return masked_status()


def clear_api_key():
    config = load_config()
    if "api_key" in config:
        config.pop("api_key")
        path = config_path()
        if config:
            try:
                path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
                os.chmod(path, FILE_MODE)
            except OSError as exc:
                LOGGER.warning("[HiAPI] could not rewrite %s: %s", path, exc)
        else:
            try:
                path.unlink(missing_ok=True)
            except OSError as exc:
                LOGGER.warning("[HiAPI] could not delete %s: %s", path, exc)


def masked_status():
    """What the UI may know: never the key itself."""
    if (os.environ.get(ENV_API_KEY) or "").strip():
        return {"configured": True, "source": "env", "last4": None}
    key = stored_api_key()
    if key:
        return {"configured": True, "source": "settings", "last4": key[-4:]}
    return {"configured": False, "source": "none", "last4": None}
