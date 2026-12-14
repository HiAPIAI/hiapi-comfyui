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
KEY_MIN_LENGTH = 8
MASK = "hk-\u2026"
# Never contains the key itself: this text ends up in the UI and the log.
KEY_FORMAT_ERROR = (
    "The HiAPI API key is not usable: it contains whitespace, control or non-ASCII characters "
    "(a newline from a copy-paste is the usual cause), or it is shorter than "
    f"{KEY_MIN_LENGTH} characters. Copy it again from https://hiapi.ai/en/dashboard/api-keys."
)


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


def validate_api_key(api_key):
    """Strip the key and reject anything requests cannot put in a header.

    A key with an inner newline makes `requests` raise InvalidHeader, and that
    error text contains the whole header value — so it never gets that far.
    """
    key = str(api_key or "").strip()
    if not key:
        return ""
    if len(key) < KEY_MIN_LENGTH:
        raise ValueError(KEY_FORMAT_ERROR)
    for character in key:
        if character.isspace() or ord(character) < 0x21 or ord(character) > 0x7E:
            raise ValueError(KEY_FORMAT_ERROR)
    return key


def mask_key(api_key):
    """`hk-…abcd` for display. Short values are masked completely."""
    key = str(api_key or "")
    return f"{MASK}{key[-4:]}" if len(key) >= 4 else MASK


def redact(text):
    """Replace the current key (environment or stored) wherever it shows up.

    Upstream error bodies and `requests` exceptions can echo the Authorization
    header; nothing this plugin prints or logs may contain it.
    """
    text = str(text or "")
    if not text:
        return text
    candidates = []
    env_key = (os.environ.get(ENV_API_KEY) or "").strip()
    if env_key:
        candidates.append(env_key)
    cached = _key_cache.get("key")
    if cached and cached not in candidates:
        candidates.append(cached)
    for key in candidates:
        if len(key) >= KEY_MIN_LENGTH and key in text:
            text = text.replace(key, mask_key(key))
    return text


def _remember(key):
    _key_cache["key"] = key or ""


_key_cache = {"key": ""}


def _remove_tmp(tmp):
    """Delete a leftover temp file (file or symlink) before creating a new one."""
    try:
        tmp.unlink()
    except FileNotFoundError:
        return
    except OSError as exc:
        LOGGER.warning("[HiAPI] could not remove the stale temp file %s: %s", tmp.name, exc)


def save_api_key(api_key):
    """Write the key with 0600 permissions. Returns the masked status."""
    key = validate_api_key(api_key)
    path = config_path()
    if not key:
        clear_api_key()
        return masked_status()
    path.parent.mkdir(parents=True, exist_ok=True)
    config = load_config()
    config["api_key"] = key
    tmp = path.with_suffix(".tmp")
    # A tmp left behind by a crash may be world-readable (or a symlink): remove
    # it first, then create the new one exclusively with the final mode, so the
    # key is never written into a file other users could read.
    _remove_tmp(tmp)
    descriptor = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, FILE_MODE)
    try:
        os.fchmod(descriptor, FILE_MODE)  # the umask must not widen it either
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(config, handle, indent=2)
            handle.write("\n")
    except Exception:
        _remove_tmp(tmp)
        raise
    os.chmod(tmp, FILE_MODE)
    os.replace(tmp, path)
    os.chmod(path, FILE_MODE)
    _remember(key)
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
    _remember("")


def masked_status():
    """What the UI may know: never the key itself."""
    if (os.environ.get(ENV_API_KEY) or "").strip():
        return {"configured": True, "source": "env", "last4": None}
    key = stored_api_key()
    if key:
        _remember(key)
        return {"configured": True, "source": "settings", "last4": key[-4:]}
    return {"configured": False, "source": "none", "last4": None}
