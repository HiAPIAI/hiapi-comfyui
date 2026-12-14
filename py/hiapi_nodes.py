"""ComfyUI nodes: one node submits a HiAPI task, one fetches a task by id.

Both nodes speak the same async task API (POST /v1/tasks, GET /v1/tasks/{id})
and share the same output shape, so a workflow that timed out can pick its
result up later without paying for a second generation.
"""

from __future__ import annotations

import json
import logging
import time

from . import hiapi_catalog as catalog
from . import hiapi_config as key_store
from . import hiapi_media as media
from .hiapi_api import (
    HiAPIClient,
    HiAPIError,
    TaskTimeout,
    error_text,
    new_idempotency_key,
    resolve_api_key,
)

LOGGER = logging.getLogger("hiapi.comfyui")

CATEGORY = "HiAPI"
POLL_INTERVAL_SECONDS = 5.0
HEARTBEAT_SECONDS = 30
MAX_WAIT_SECONDS = 7200
SEED_MAX = 0xFFFFFFFFFFFFFFFF

# wait_timeout_seconds sentinels: -2 = pick a budget from the model, -1 = wait
# until the task reaches a terminal state, 0 = read the task once and return.
WAIT_AUTO = -2
WAIT_FOREVER = -1
# Auto budgets: video models routinely need 20+ minutes, images and audio a few.
AUTO_WAIT_BY_CATEGORY = {"video": 1800, "image": 600, "audio": 600}
AUTO_WAIT_UNKNOWN_SECONDS = 600
# "HiAPI Get Task Result" does not know the model, so it uses one budget.
AUTO_WAIT_RESULT_SECONDS = 900

SLOTS = {1: "image", 2: "video", 3: "audio"}

VIDEO_TYPE = "VIDEO" if media.has_video_type() else "STRING"

OUTPUT_TYPES = ("STRING", "IMAGE", VIDEO_TYPE, "AUDIO", "STRING")
OUTPUT_NAMES = ("output_url", "image", "video", "audio", "task_id")

# The API key is not a node input on purpose: anything on a node ends up in the
# saved workflow and in generated PNG/MP4 metadata. It is read from the
# HIAPI_API_KEY environment variable or from ComfyUI's settings.


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def _status(node_id, text):
    """Status line on the node and in the ComfyUI log. Never fails a run.

    Everything shown here is redacted first: node status is user-visible and
    error strings from upstream can echo the Authorization header.
    """
    text = key_store.redact(text)
    print(f"[HiAPI] {text}", flush=True)
    if node_id is None:
        return
    try:
        from server import PromptServer

        PromptServer.instance.send_progress_text(text, node_id)
    except Exception:
        pass


def _progress_bar(node_id):
    """ComfyUI's own progress bar (shows up in the web UI). Never fails a run."""
    if node_id is None:
        return None
    try:
        import comfy.utils

        return comfy.utils.ProgressBar(100, node_id=node_id)
    except Exception:
        return None


def _update_progress(bar, value):
    if bar is None:
        return
    try:
        bar.update_absolute(max(0, min(100, int(value))), 100)
    except Exception:
        pass


def _stop_if_interrupted():
    try:
        import comfy.model_management as model_management

        model_management.throw_exception_if_processing_interrupted()
    except ImportError:
        return


def _is_interrupt(exc):
    try:
        import comfy.model_management as model_management

        return isinstance(exc, model_management.InterruptProcessingException)
    except Exception:
        return False


def _linked_outputs(prompt_graph, node_id):
    """Which of image/video/audio sockets have a connection in this prompt.

    Unknown graph means all of them, so nothing that is wired is left empty.
    """
    if not isinstance(prompt_graph, dict) or node_id is None:
        return set(SLOTS.values())
    linked = set()
    for node in prompt_graph.values():
        if not isinstance(node, dict):
            continue
        for value in (node.get("inputs") or {}).values():
            if isinstance(value, list) and len(value) == 2 and str(value[0]) == str(node_id):
                try:
                    index = int(value[1])
                except (TypeError, ValueError):
                    continue
                if index in SLOTS:
                    linked.add(SLOTS[index])
    return linked


def _parse_params(params_json):
    text = (params_json or "").strip()
    if not text:
        return {}
    try:
        value = json.loads(text)
    except ValueError as exc:
        raise HiAPIError(f"params_json is not valid JSON ({exc}). Leave it empty to use the model defaults.", code="bad_params")
    if not isinstance(value, dict):
        raise HiAPIError("params_json must be a JSON object, for example {\"resolution\": \"1 MP\"}.", code="bad_params")
    return value


def _check_enums(model, inputs):
    """Catch a typo before it costs a request instead of after."""
    fields = {str(f.get("name")): f for f in catalog.model_inputs(model)}
    for name, value in inputs.items():
        field = fields.get(name)
        if not field or not field.get("enum") or value is None:
            continue
        allowed = [str(item) for item in field["enum"]]
        values = value if isinstance(value, list) else [value]
        for item in values:
            if str(item) not in allowed:
                raise HiAPIError(
                    f"{name}={item!r} is not a valid value for {model}. "
                    f"Allowed: {', '.join(allowed[:12])}{' ...' if len(allowed) > 12 else ''}",
                    code="bad_params",
                )


def _missing_required(model, inputs):
    missing = []
    for field in catalog.model_inputs(model):
        if not field.get("required"):
            continue
        name = str(field.get("name") or "")
        value = inputs.get(name)
        if value is None or value == "" or value == []:
            missing.append(name)
    return missing


def _resolve_wait_seconds(wait_timeout_seconds, model=None):
    """Turn the node's wait widget into seconds.

    `-2` (default) picks a budget from the selected model's category: 1800 s for
    video, 600 s for image/audio; without a model it uses 900 s. `-1` waits
    until the task ends, `0` reads it once, any positive number is used as-is.
    """
    try:
        value = int(wait_timeout_seconds)
    except (TypeError, ValueError):
        value = WAIT_AUTO
    if value != WAIT_AUTO:
        return value
    if not model:
        return AUTO_WAIT_RESULT_SECONDS
    category = str((catalog.get_model(model) or {}).get("category") or "").lower()
    return AUTO_WAIT_BY_CATEGORY.get(category, AUTO_WAIT_UNKNOWN_SECONDS)


def _text_field(model):
    names = {str(f.get("name")) for f in catalog.model_inputs(model)}
    for candidate in ("prompt", "text"):
        if candidate in names:
            return candidate
    return "prompt"


def _uploaded_urls(client, image, node_id):
    content = media.tensor_to_png_bytes(image)
    if not content:
        return None
    _status(node_id, "uploading the input image to HiAPI")
    return client.upload_image("comfyui_input.png", content, "image/png")


def build_inputs(client, model, prompt, params, seed, image, node_id=None):
    """Merge model defaults, the user's params_json, the prompt, seed and image."""
    inputs = catalog.default_params(model)
    inputs.update(params)

    text_field = _text_field(model)
    text = (prompt or "").strip()
    if text and text_field not in inputs:
        inputs[text_field] = text

    fields = {str(f.get("name")): f for f in catalog.model_inputs(model)}
    if "seed" in fields and "seed" not in inputs:
        inputs["seed"] = int(seed)

    if image is not None:
        field = catalog.image_field(model)
        if not field:
            LOGGER.warning(
                "[HiAPI] %s declares no image field; the wired IMAGE is ignored (video/audio URLs go in params_json)",
                model,
            )
            _status(node_id, f"{model} takes no image input; the wired IMAGE is ignored")
        elif field in inputs and params.get(field):
            LOGGER.info("[HiAPI] %s: keeping the %s value from params_json, not uploading the wired image", model, field)
        else:
            url = _uploaded_urls(client, image, node_id)
            if url:
                inputs[field] = [url] if str(fields[field].get("type")) == "string[]" else url

    _check_enums(model, inputs)
    missing = _missing_required(model, inputs)
    if missing:
        raise HiAPIError(_missing_required_message(model, fields, missing), code="missing_input")
    return inputs


def _missing_required_message(model, fields, missing):
    """Say what to do for each missing field, without pointing at the IMAGE socket
    when the field wants a video or audio link."""
    parts = []
    for name in missing:
        field = fields.get(name) or {}
        if catalog.is_image_field(field):
            parts.append(f"{name} (an image: wire an IMAGE input or set it in params_json)")
        elif catalog.is_url_field(field):
            kind = catalog.url_field_kind(field)
            parts.append(
                f"{name} (a {kind} URL: HiAPI needs a link, so paste one into params_json; "
                f"an IMAGE input cannot fill it)"
            )
        else:
            parts.append(f"{name} (set it in params_json)")
    return f"{model} is missing required input: {', '.join(parts)}."


def _result_urls(data):
    """[(url, declared type, expireAt)] for every downloadable output."""
    outputs = data.get("output") or []
    urls = []
    for item in outputs:
        if not isinstance(item, dict):
            continue
        url = item.get("url")
        if isinstance(url, str) and url.startswith(("http://", "https://")):
            urls.append((url, item.get("type"), item.get("expireAt")))
    return urls


def _expire_note(expire_at):
    """Nothing if the link is still valid, otherwise when it died."""
    try:
        timestamp = float(expire_at)
    except (TypeError, ValueError):
        return None
    if timestamp > time.time():
        return None
    return time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime(timestamp))


def build_outputs(data, task_id, wanted=None, prefix="result"):
    """(output_url, image, video, audio, task_id) from a finished task."""
    wanted = set(SLOTS.values()) if wanted is None else set(wanted)
    entries = _result_urls(data)
    output_url = "\n".join(url for url, _declared, _expire in entries)

    image = video = audio = None
    failures = []
    expired = []
    image_urls = []
    for url, declared, expire_at in entries:
        kind = media.url_kind(url, declared)
        if kind == "image" and "image" in wanted:
            image_urls.append((url, expire_at))
        elif kind == "video" and "video" in wanted and video is None:
            video, failure = _video_output(url, prefix)
            if failure:
                failures.append(f"video ({failure})")
                expired.append(_expire_note(expire_at))
        elif kind == "audio" and "audio" in wanted and audio is None:
            audio, failure = _audio_output(url, prefix)
            if failure:
                failures.append(f"audio ({failure})")
                expired.append(_expire_note(expire_at))

    if image_urls:
        try:
            paths = [media.download_to_temp(url, "image", prefix) for url, _expire in image_urls]
            image = media.image_files_to_tensor(paths)
        except Exception as exc:
            failures.append(f"image ({exc})")
            for _url, expire_at in image_urls:
                expired.append(_expire_note(expire_at))

    if failures:
        notes = [note for note in expired if note]
        if notes:
            # Telling the user to re-read an expired link would waste their time.
            raise HiAPIError(
                f"HiAPI task {task_id} finished, but its result link expired on {notes[0]} before it could be "
                f"fetched ({', '.join(failures)}). Temporary results last about 7 days: generate again if you "
                f"still need the file, or ask for \"storage\": \"persistent\" next time.",
                code="result_expired",
                task_id=task_id,
            )
        # The generation is done and billed, so say how to get the result back
        # without paying for a second run.
        raise HiAPIError(
            f"HiAPI task {task_id} finished but its result could not be fetched: {', '.join(failures)}. "
            f"Re-read it with the \"HiAPI Get Task Result\" node and task_id {task_id} instead of generating again.",
            code="result_fetch_failed",
            task_id=task_id,
        )
    return output_url, image, video, audio, str(task_id)


def _video_output(url, prefix):
    try:
        path = media.download_to_temp(url, "video", prefix)
    except Exception as exc:
        LOGGER.warning("[HiAPI] could not download the result video (%s)", key_store.redact(exc))
        return None, str(exc)
    value = media.video_value_from_file(path)
    if value is not None:
        return value, None
    return str(path), None


def _audio_output(url, prefix):
    try:
        path = media.download_to_temp(url, "audio", prefix)
        return media.audio_tensor_from_file(path), None
    except Exception as exc:
        LOGGER.warning("[HiAPI] could not load the result audio (%s)", key_store.redact(exc))
        return None, str(exc)


def _format_elapsed(seconds):
    """45s / 5m30s / 1h02m05s: what a user watching a long wait needs to see."""
    total = max(0, int(seconds))
    if total < 60:
        return f"{total}s"
    minutes, sec = divmod(total, 60)
    if minutes < 60:
        return f"{minutes}m{sec:02d}s"
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h{minutes:02d}m{sec:02d}s"


def _waiter(node_id, task_id, budget, clock=time.time):
    """Status text on every state change, plus a heartbeat, plus a progress bar.

    A video task can sit in `handling` for 20 minutes, so reprint the same line
    every HEARTBEAT_SECONDS: one stale line looks like a hung node in the web UI.
    """
    started = clock()
    bar = _progress_bar(node_id)
    state = {"status": "queued", "last_emit": started}

    def emit(elapsed):
        state["last_emit"] = clock()
        _status(node_id, f"HiAPI task {task_id}: {state['status']} ({_format_elapsed(elapsed)})")

    def on_status(status, _data):
        _stop_if_interrupted()
        state["status"] = status
        emit(clock() - started)

    def on_tick(elapsed, status, _data):
        _stop_if_interrupted()
        if status:
            state["status"] = status
        if budget and budget > 0:
            _update_progress(bar, min(95, elapsed / budget * 100))
        if clock() - state["last_emit"] >= HEARTBEAT_SECONDS:
            emit(elapsed)

    return on_status, on_tick


def _submit(client, model, inputs, node_id):
    key = new_idempotency_key()
    model_name, route = catalog.split_route(model)
    _status(node_id, f"submitting {model} ({catalog.describe(catalog.get_model(model) or {})}) to HiAPI")
    task_id, _key = client.create_task(model_name, inputs, idempotency_key=key, route=route)
    _status(node_id, f"HiAPI task {task_id} queued for {model}")
    return task_id


def _wait(client, task_id, budget, node_id):
    on_status, on_tick = _waiter(node_id, task_id, budget)
    try:
        data, elapsed = client.wait_for_task(
            task_id, poll_interval=POLL_INTERVAL_SECONDS, timeout=budget,
            on_status=on_status, on_tick=on_tick,
        )
    except TaskTimeout as exc:
        # Not a failure: the task is still running server-side and billed once.
        _status(node_id, f"{exc} The task id output lets you fetch it later.")
        return None, None
    except BaseException as exc:
        if _is_interrupt(exc):
            # Cancel stops the local wait only. ComfyUI drops the message of an
            # InterruptProcessingException, so raise a plain error that carries
            # the task id: otherwise the id is lost when nobody reads the log.
            message = (
                f"Wait stopped before the task finished. HiAPI task {task_id} keeps running and is billed: "
                f'read it later with the "HiAPI Get Task Result" node and this task id.'
            )
            _status(node_id, message)
            raise HiAPIError(message, code="wait_cancelled", task_id=task_id) from None
        raise
    _status(node_id, f"HiAPI task {task_id} finished in {int(elapsed)}s")
    _update_progress(_progress_bar(node_id), 100)
    return data, elapsed


# --------------------------------------------------------------------------
# nodes
# --------------------------------------------------------------------------
class HiAPITask:
    """Submit one HiAPI generation task and wait for its result."""

    @classmethod
    def INPUT_TYPES(cls):
        models = catalog.model_ids()
        if not models:
            models = ["(model list unavailable - check https://hiapi.ai/docs/models.json)"]
        default_model = models[0]
        for preferred in ("flux-2-klein-4b/text-to-image", "nano-banana-2", "seedance-2.0-mini"):
            if preferred in models:
                default_model = preferred
                break
        return {
            "required": {
                "model": (
                    models,
                    {
                        "default": default_model,
                        "tooltip": "Image, video and audio models that are online on HiAPI, grouped by category.",
                    },
                ),
                "prompt": (
                    "STRING",
                    {"multiline": True, "default": "", "dynamicPrompts": True,
                     "tooltip": "Main text input. Goes to the model's prompt (or text) field."},
                ),
                "params_json": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "",
                        "tooltip": "Extra parameters as JSON (resolution, aspect_ratio, ...). "
                                   "Empty uses the selected model's schema defaults.",
                    },
                ),
                "seed": (
                    "INT",
                    # "fixed" keeps ComfyUI's cache: re-queueing with unchanged inputs
                    # costs nothing, a changed input is a new paid generation.
                    {"default": 0, "min": 0, "max": SEED_MAX, "control_after_generate": "fixed",
                     "tooltip": "Passed to models that declare a seed field. The control after generate stays "
                                "'fixed': re-queueing with the same inputs hits ComfyUI's cache and costs nothing."},
                ),
                "wait_timeout_seconds": (
                    "INT",
                    {"default": WAIT_AUTO, "min": WAIT_AUTO, "max": MAX_WAIT_SECONDS, "step": 30,
                     "tooltip": "Seconds to wait for the result. -2 = auto (video 1800s, image/audio 600s), "
                                "-1 = wait until the task finishes, 0 = submit and return the task id at once."},
                ),
            },
            "optional": {
                "image": ("IMAGE", {"tooltip": "Reference image; uploaded and filled into the model's image field."}),
            },
            "hidden": {"unique_id": "UNIQUE_ID", "prompt_graph": "PROMPT"},
        }

    RETURN_TYPES = OUTPUT_TYPES
    RETURN_NAMES = OUTPUT_NAMES
    FUNCTION = "run"
    CATEGORY = CATEGORY
    DESCRIPTION = "Generate an image, video or audio clip through HiAPI's unified async task API."

    def run(self, model, prompt, params_json, seed, wait_timeout_seconds,
            image=None, unique_id=None, prompt_graph=None):
        node_id = unique_id
        try:
            key = resolve_api_key()
            client = HiAPIClient(key)
            params = _parse_params(params_json)
            inputs = build_inputs(client, model, prompt, params, seed, image, node_id)
            task_id = _submit(client, model, inputs, node_id)
            budget = _resolve_wait_seconds(wait_timeout_seconds, model)
            data, _elapsed = _wait(client, task_id, budget, node_id)
            if data is None:
                return ("", None, None, None, task_id)
            wanted = _linked_outputs(prompt_graph, node_id)
            return build_outputs(data, task_id, wanted, prefix="hiapi")
        except HiAPIError as exc:
            LOGGER.error("[HiAPI] %s", key_store.redact(exc))
            raise RuntimeError(error_text(exc)) from exc


class HiAPIGetTaskResult:
    """Read a HiAPI task by id and turn its result into ComfyUI values."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "task_id": (
                    "STRING",
                    {"default": "", "multiline": False,
                     "tooltip": "The task_id printed by a HiAPI Task node (or from the HiAPI dashboard)."},
                ),
                "wait_timeout_seconds": (
                    "INT",
                    {"default": WAIT_AUTO, "min": WAIT_AUTO, "max": MAX_WAIT_SECONDS, "step": 30,
                     "tooltip": "Seconds to wait while the task is still running. -2 = auto (900s), "
                                "-1 = wait until it finishes, 0 = read the current state once."},
                ),
            },
            "hidden": {"unique_id": "UNIQUE_ID", "prompt_graph": "PROMPT"},
        }

    RETURN_TYPES = OUTPUT_TYPES
    RETURN_NAMES = OUTPUT_NAMES
    FUNCTION = "run"
    CATEGORY = CATEGORY
    DESCRIPTION = "Fetch an existing HiAPI task by id (for runs that timed out or were cancelled)."

    def run(self, task_id, wait_timeout_seconds=WAIT_AUTO, unique_id=None, prompt_graph=None):
        task_id = (task_id or "").strip()
        try:
            if not task_id:
                raise HiAPIError("task_id is empty; copy it from the HiAPI Task node or the dashboard.", code="missing_task_id")
            client = HiAPIClient(resolve_api_key())
            data, _elapsed = _wait(client, task_id, _resolve_wait_seconds(wait_timeout_seconds), unique_id)
            if data is None:
                return ("", None, None, None, task_id)
            wanted = _linked_outputs(prompt_graph, unique_id)
            return build_outputs(data, task_id, wanted, prefix="hiapi_result")
        except HiAPIError as exc:
            LOGGER.error("[HiAPI] %s", key_store.redact(exc))
            raise RuntimeError(error_text(exc)) from exc
