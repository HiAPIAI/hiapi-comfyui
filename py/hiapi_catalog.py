"""Model catalog for the HiAPI ComfyUI nodes.

The node dropdown and the parameter defaults are generated from HiAPI's
public model index (https://hiapi.ai/docs/models.json), so a new model on the
platform shows up here without a plugin release. A trimmed snapshot of that
index ships with the package and is used when the network is unavailable.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from pathlib import Path

LOGGER = logging.getLogger("hiapi.comfyui")

MODELS_URL = "https://hiapi.ai/docs/models.json"
SNAPSHOT_PATH = Path(__file__).resolve().parent.parent / "models_snapshot.json"

MEMORY_TTL_SECONDS = 300
DISK_CACHE_TTL_SECONDS = 24 * 3600
FETCH_TIMEOUT_SECONDS = 8
ENV_DISABLE_FETCH = "HIAPI_DISABLE_CATALOG_FETCH"

# Category order in the dropdown: the common cases first.
CATEGORY_ORDER = ("image", "video", "audio", "3d")
SUPPORTED_CATEGORIES = ("image", "video", "audio")

# Fields the node itself fills, so they are never pre-filled as defaults.
RESERVED_FIELDS = ("prompt", "seed")
# Input fields that carry a reference image. Only these get the wired IMAGE; a
# video/audio URL field must be filled by the user (an uploaded PNG in
# video_url is a guaranteed 422 at best). Most specific first.
IMAGE_FIELD_CANDIDATES = (
    "image_urls",
    "image_input",
    # gpt-image-2/image-to-image names its reference images `input_urls`; the
    # model page describes it as "array of reference image URLs, 1 to 16".
    # No other model in the catalog uses this name (checked in the snapshot).
    "input_urls",
    "image_url",
    "images",
    "image",
    "input_image",
    "first_frame_url",
    "first_frame_image",
    "last_frame_url",
    "last_frame_image",
    "start_image_url",
    "end_image_url",
    "reference_image_urls",
    "reference_image_url",
    "reference_image",
    "mask_url",
    "mask",
    "markup_url",
    "init_image_url",
    "person_image_url",
    "product_image_url",
    "model_image",
    "garment_image",
    "style_image",
    "subject_image",
)
# Names that look like image fields but carry a prompt or an enum, never a URL.
IMAGE_FIELD_EXCLUDE = frozenset({"image_prompt", "image_size", "num_images", "images_per_prompt"})
# Name fragments that still mean "this is a picture" for models added later.
IMAGE_NAME_TOKENS = ("image", "mask", "markup")
IMAGE_NAME_SUFFIXES = ("_url", "_urls", "_image", "_images")

_lock = threading.Lock()
_state = {"catalog": None, "loaded_at": 0.0, "source": None}


# --------------------------------------------------------------------------
# loading
# --------------------------------------------------------------------------
def _trim(model):
    """Keep the fields the plugin uses; the raw index is much bigger."""
    keep = ("id", "title", "category", "capability", "availability", "protocol", "input", "pricing", "docs")
    out = {key: model[key] for key in keep if key in model}
    out.setdefault("input", [])
    return out


def _normalize(payload):
    models = payload.get("models") if isinstance(payload, dict) else payload
    if not isinstance(models, list):
        raise ValueError("model index has no models list")
    return {
        "generatedAt": (payload.get("generatedAt") if isinstance(payload, dict) else None),
        "models": [_trim(m) for m in models if isinstance(m, dict) and m.get("id")],
    }


def load_snapshot():
    try:
        with open(SNAPSHOT_PATH, encoding="utf-8") as handle:
            return _normalize(json.load(handle))
    except (OSError, ValueError) as exc:  # a broken snapshot must not break ComfyUI
        LOGGER.warning("[HiAPI] model snapshot unreadable: %s", exc)
        return {"generatedAt": None, "models": []}


def cache_path():
    """Where a fetched index is cached: ComfyUI's user dir when available."""
    try:
        import folder_paths  # provided by ComfyUI

        base = Path(folder_paths.get_user_directory()) / "hiapi"
    except Exception:
        base = Path(__file__).resolve().parent.parent / ".cache"
    return base / "models_cache.json"


def _read_disk_cache(max_age=DISK_CACHE_TTL_SECONDS):
    path = cache_path()
    try:
        if not path.is_file():
            return None
        if max_age is not None and time.time() - path.stat().st_mtime > max_age:
            return None
        with open(path, encoding="utf-8") as handle:
            return _normalize(json.load(handle))
    except (OSError, ValueError):
        return None


def _write_disk_cache(payload):
    path = cache_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as handle:
            json.dump(payload, handle)
        os.replace(tmp, path)
    except OSError as exc:
        LOGGER.info("[HiAPI] could not cache the model index: %s", exc)


def fetch_models(url=MODELS_URL, timeout=FETCH_TIMEOUT_SECONDS):
    """Download the public index. Never billed; no API key needed."""
    import requests

    response = requests.get(url, timeout=timeout, headers={"Accept": "application/json"})
    response.raise_for_status()
    payload = response.json()
    return payload


def load_catalog(refresh=False, allow_network=None, fetcher=None):
    """Return {"models": [...]} — memory cache, disk cache, network, snapshot."""
    now = time.time()
    with _lock:
        if not refresh and _state["catalog"] is not None and now - _state["loaded_at"] < MEMORY_TTL_SECONDS:
            return _state["catalog"]

    if allow_network is None:
        allow_network = not os.environ.get(ENV_DISABLE_FETCH)

    catalog = None
    source = None
    if allow_network:
        fetcher = fetcher or fetch_models
        try:
            payload = fetcher()
            catalog = _normalize(payload)
            source = "network"
            # Cache the raw (untrimmed) payload so a later version can widen it.
            _write_disk_cache(payload if isinstance(payload, dict) else {"models": payload})
        except Exception as exc:  # offline, DNS, 5xx, bad JSON: fall through
            LOGGER.info("[HiAPI] model index fetch failed, falling back: %s", exc)

    if catalog is None:
        catalog = _read_disk_cache()
        source = "cache" if catalog else None
    if catalog is None:
        catalog = load_snapshot()
        source = "snapshot"

    with _lock:
        _state["catalog"] = catalog
        _state["loaded_at"] = time.time()
        _state["source"] = source
    return catalog


def catalog_source():
    with _lock:
        return _state["source"]


def start_background_refresh():
    """Refresh the index off the main thread so startup is never delayed."""

    def worker():
        try:
            load_catalog(refresh=True)
        except Exception:  # already logged; a thread must not crash loudly
            pass

    thread = threading.Thread(target=worker, name="hiapi-catalog-refresh", daemon=True)
    thread.start()
    return thread


# --------------------------------------------------------------------------
# queries
# --------------------------------------------------------------------------
def is_selectable(model):
    return (
        str(model.get("availability") or "online").lower() == "online"
        and str(model.get("protocol") or "tasks").lower() == "tasks"
        and str(model.get("category") or "").lower() in SUPPORTED_CATEGORIES
    )


def _sort_key(model):
    category = str(model.get("category") or "").lower()
    try:
        rank = CATEGORY_ORDER.index(category)
    except ValueError:
        rank = len(CATEGORY_ORDER)
    return (rank, str(model.get("id") or ""))


def selectable_models(catalog=None):
    catalog = catalog or load_catalog()
    models = [m for m in catalog.get("models", []) if is_selectable(m)]
    models.sort(key=_sort_key)
    return models


def model_ids(catalog=None):
    return [m["id"] for m in selectable_models(catalog)]


def get_model(model_id, catalog=None):
    if not model_id:
        return None
    catalog = catalog or load_catalog()
    for model in catalog.get("models", []):
        if model.get("id") == model_id:
            return model
    return None


def model_inputs(model_id, catalog=None):
    model = get_model(model_id, catalog)
    return list(model.get("input") or []) if model else []


def _is_media_field(field):
    """A field that takes a URL rather than a plain value."""
    name = str(field.get("name") or "")
    return name in IMAGE_FIELD_CANDIDATES or name.endswith("_url") or name.endswith("_urls")


def is_image_field(field):
    """True only for fields that really take a picture URL.

    Judged by name, not by "any *_url": `video_url`, `audio_url`,
    `reference_video_urls` and friends must never receive an uploaded PNG.
    """
    name = str(field.get("name") or "")
    if not name or name in IMAGE_FIELD_EXCLUDE:
        return False
    if str(field.get("type") or "") not in ("string", "string[]"):
        return False
    if name in IMAGE_FIELD_CANDIDATES:
        return True
    return any(token in name for token in IMAGE_NAME_TOKENS) and name.endswith(IMAGE_NAME_SUFFIXES)


def is_url_field(field):
    """A URL field that is not an image one: video, audio, files."""
    name = str(field.get("name") or "")
    return bool(name) and _is_media_field(field) and not is_image_field(field)


def url_field_kind(field):
    """human word for the missing-required error message"""
    name = str(field.get("name") or "").lower()
    for token in ("video", "audio", "subtitle", "file", "link"):
        if token in name:
            return token
    return "media"


def default_params(model_id, catalog=None):
    """The `params_json` default: every optional non-media field's default."""
    params = {}
    for field in model_inputs(model_id, catalog):
        name = str(field.get("name") or "")
        if not name or name in RESERVED_FIELDS or _is_media_field(field):
            continue
        if "default" in field:
            params[name] = field["default"]
    return params


def image_field(model_id, catalog=None):
    """Which schema field the wired IMAGE goes into, if any.

    Only fields the schema declares as image fields are considered, so a video
    or audio model never gets an uploaded PNG in its required media field.
    """
    fields = {str(f.get("name")): f for f in model_inputs(model_id, catalog)}
    ordered = [name for name in IMAGE_FIELD_CANDIDATES if name in fields]
    for name, field in fields.items():
        if name not in ordered and is_image_field(field):
            ordered.append(name)
    if not ordered:
        return None
    # A required image field beats an optional one, then the name priority.
    required = [name for name in ordered if fields[name].get("required")]
    return (required or ordered)[0]


def required_fields(model_id, catalog=None):
    return [str(f.get("name")) for f in model_inputs(model_id, catalog) if f.get("required")]


def split_route(model_id):
    """`gpt-image-2.5-flare@pro` -> ("gpt-image-2.5-flare", "pro").

    The catalog still spells routes with `@`, while the task API takes an
    optional top-level `route` field (documented as the preferred spelling).
    The dropdown keeps the catalog id so it stays one click."""
    model_id = str(model_id or "")
    base, separator, route = model_id.rpartition("@")
    if separator and base and route:
        return base, route
    return model_id, None


def describe(model):
    """Short "category · price" hint used in logs and the JS tooltips."""
    category = model.get("category") or "?"
    pricing = model.get("pricing") or {}
    if pricing.get("from") is None:
        return category
    unit = pricing.get("unit") or pricing.get("unitKey") or ""
    return f"{category} · from ${pricing['from']} {unit}".strip()
