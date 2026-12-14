"""Minimal HiAPI async task client (https://api.hiapi.sh).

Only what the ComfyUI nodes need: create a task, read it back, upload a
reference image, read the account balance. Every request is a plain
`requests` call, so the whole thing is easy to stub in tests.

Billing safety: creating a task costs money, so one user run always uses one
Idempotency-Key. Network hiccups on that single submit are retried with the
same key, which makes the replay free instead of a second paid task.
"""

from __future__ import annotations

import logging
import os
import time
import uuid
import requests

LOGGER = logging.getLogger("hiapi.comfyui")

DEFAULT_BASE_URL = "https://api.hiapi.sh"
ENV_API_KEY = "HIAPI_API_KEY"
ENV_BASE_URL = "HIAPI_BASE_URL"

SUBMIT_PATH = "/v1/tasks"
TASK_PATH = "/v1/tasks/{task_id}"
UPLOAD_PATH = "/v1/uploads"
BALANCE_PATH = "/v1/account/balance"
USER_AGENT = "hiapi-comfyui/0.1 (+https://hiapi.ai)"

# A submit that times out has an unknown outcome; retrying it with the same
# Idempotency-Key is safe (the API replays the same task) but each attempt
# still costs wall time, so keep the budget small.
SUBMIT_TIMEOUT_SECONDS = 60
SUBMIT_ATTEMPTS = 3
GET_TIMEOUT_SECONDS = 30
UPLOAD_TIMEOUT_SECONDS = 60
BACKOFF_SECONDS = 1.5

# Read-only polling tolerates transient failures; a submit does not retry on
# anything that could be a real rejection.
RETRYABLE_GET_STATUS = (429, 500, 502, 503, 504)
RETRYABLE_SUBMIT_STATUS = (429, 500, 502, 503, 504)
SUCCESS_STATUS = {"success", "succeeded"}
FAILED_STATUS = {"fail", "failed", "error", "canceled", "cancelled"}


class HiAPIError(RuntimeError):
    """An API error with a user-facing message (no secrets in it)."""

    def __init__(self, message, code=None, status=None, task_id=None):
        super().__init__(message)
        self.code = code
        self.status = status
        self.task_id = task_id


class TaskTimeout(HiAPIError):
    """The task is still running when the local wait budget ran out."""

    def __init__(self, task_id, waited_seconds, status):
        waited = f" after {int(waited_seconds)}s" if waited_seconds >= 1 else ""
        super().__init__(
            f"HiAPI task {task_id} is still {status or 'running'}{waited}. "
            f"It keeps running (and is billed): fetch it later with the "
            f'"HiAPI Get Task Result" node and this task id.',
            code="wait_timeout",
            task_id=task_id,
        )
        self.waited_seconds = waited_seconds


def resolve_api_key(value=None):
    """Resolve the key without ever storing it in a workflow.

    Order: the `HIAPI_API_KEY` environment variable, then whatever the user
    saved in ComfyUI's settings (stored by the plugin in `user/hiapi/config.json`).
    The key is stripped and validated before use: a value with an inner newline
    would otherwise travel into a request header (and into its error message).
    """
    from . import hiapi_config  # local import: keeps the client importable alone

    try:
        key = value or os.environ.get(ENV_API_KEY) or hiapi_config.stored_api_key()
    except Exception:  # pragma: no cover - config is best effort
        key = value or os.environ.get(ENV_API_KEY) or ""
    key = (key or "").strip()
    if not key:
        raise HiAPIError(
            "No HiAPI API key. Set the HIAPI_API_KEY environment variable, or paste one into "
            "ComfyUI Settings → HiAPI API key (it is stored outside your workflows). "
            "Create a key at https://hiapi.ai/en/dashboard/api-keys.",
            code="missing_api_key",
        )
    try:
        return hiapi_config.validate_api_key(key)
    except ValueError as exc:
        raise HiAPIError(str(exc), code="bad_api_key_format") from None


def resolve_base_url(value=None):
    return (value or os.environ.get(ENV_BASE_URL) or DEFAULT_BASE_URL).rstrip("/")


def new_idempotency_key():
    return str(uuid.uuid4())


def _is_transient(exc):
    """Only network hiccups are worth retrying; a malformed key never is."""
    return isinstance(exc, HiAPIError) and exc.code == "network"


def _short(text, limit=600):
    """One-line error text. Every message that leaves this module goes through
    here, and the key is redacted first so an upstream echo cannot leak it."""
    from . import hiapi_config

    text = hiapi_config.redact(text)
    text = " ".join(str(text or "").split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


class HiAPIClient:
    """Thin synchronous client. `session` is injectable for tests."""

    def __init__(self, api_key, base_url=None, session=None):
        self.api_key = api_key
        self.base_url = resolve_base_url(base_url)
        self.session = session if session is not None else requests.Session()

    # -- plumbing ---------------------------------------------------------
    def _headers(self, extra=None):
        headers = {"Authorization": f"Bearer {self.api_key}", "User-Agent": USER_AGENT}
        if extra:
            headers.update(extra)
        return headers

    def _request(self, method, path, *, timeout, **kwargs):
        url = f"{self.base_url}{path}"
        kwargs["headers"] = self._headers(kwargs.pop("headers", None))
        kwargs["timeout"] = timeout
        try:
            return self.session.request(method, url, **kwargs)
        except (requests.exceptions.InvalidHeader, requests.exceptions.InvalidURL) as exc:
            # Deterministic, and requests puts the whole header value in the
            # message: never retry it and never print it unredacted.
            raise HiAPIError(
                "HiAPI cannot build a valid request header from this API key. "
                "Copy the key again from https://hiapi.ai/en/dashboard/api-keys "
                f"({_short(exc)}).",
                code="bad_api_key_format",
            ) from None
        except requests.exceptions.RequestException as exc:
            raise HiAPIError(f"HiAPI request failed ({method} {path}): {_short(exc)}", code="network") from exc

    @staticmethod
    def _payload(response):
        try:
            body = response.json()
        except ValueError:
            return None, response.text
        if isinstance(body, dict):
            return body, None
        return None, body

    def _error_from(self, response, body, fallback):
        code = None
        message = None
        if isinstance(body, dict):
            data = body.get("data") if isinstance(body.get("data"), dict) else {}
            err = data.get("error") if isinstance(data.get("error"), dict) else {}
            code = body.get("code") or err.get("code")
            message = body.get("message") or err.get("message") or body.get("msg")
        hint = _status_hint(response.status_code)
        detail = _short(message) or fallback
        text = f"{detail}{hint}" if hint else detail
        return HiAPIError(text, code=code, status=response.status_code)

    # -- endpoints --------------------------------------------------------
    def create_task(self, model, inputs, idempotency_key=None, callback_url=None,
                    storage=None, route=None, attempts=SUBMIT_ATTEMPTS, sleep=time.sleep):
        """POST /v1/tasks. Returns (task id, idempotency key).

        `route` is the documented top-level field for the `model@route` spelling
        in the catalog (`@` is the legacy form). It participates in the
        idempotency hash, so it must be part of the same request body.

        Retries (same Idempotency-Key) on network errors, timeouts, 409 (the
        previous attempt is still being accepted) and 5xx. Everything else is
        raised immediately, because retrying a rejected request cannot help.
        """
        key = idempotency_key or new_idempotency_key()
        payload = {"model": model, "input": inputs}
        if route:
            payload["route"] = route
        if callback_url:
            payload["callback"] = {"url": callback_url}
        if storage:
            payload["storage"] = storage
        headers = {"Idempotency-Key": key, "Content-Type": "application/json"}

        last_error = None
        for attempt in range(1, max(1, attempts) + 1):
            try:
                response = self._request("POST", SUBMIT_PATH, timeout=SUBMIT_TIMEOUT_SECONDS,
                                         json=payload, headers=headers)
            except HiAPIError as exc:
                last_error = exc
                if attempt >= attempts or not _is_transient(exc):
                    raise
                sleep(BACKOFF_SECONDS * attempt)
                continue

            body, raw = self._payload(response)
            status = response.status_code
            if status in (409,) or status in RETRYABLE_SUBMIT_STATUS:
                last_error = self._error_from(response, body, f"HTTP {status}")
                if attempt >= attempts:
                    raise HiAPIError(
                        f"HiAPI could not accept the task ({last_error}). "
                        f"Idempotency key {key[:8]}... makes a retry safe.",
                        code=last_error.code,
                        status=status,
                    )
                sleep(BACKOFF_SECONDS * attempt)
                continue

            if status >= 400:
                raise self._error_from(response, body, f"HTTP {status}")

            if not isinstance(body, dict):
                raise HiAPIError(f"HiAPI returned an unexpected response: {_short(raw)}", code="bad_response")
            if body.get("code") not in (None, 200, "200"):
                raise self._error_from(response, body, "task creation rejected")
            data = body.get("data") if isinstance(body.get("data"), dict) else {}
            task_id = data.get("taskId") or data.get("task_id") or body.get("taskId")
            if not task_id:
                raise HiAPIError(f"HiAPI response has no taskId: {_short(raw)}", code="bad_response")
            return str(task_id), key

        raise last_error or HiAPIError("HiAPI task creation failed", code="submit_failed")

    def get_task(self, task_id, attempts=3, sleep=time.sleep):
        """GET /v1/tasks/{id}. Retries transient failures, returns `data`."""
        last_error = None
        for attempt in range(1, max(1, attempts) + 1):
            try:
                response = self._request("GET", TASK_PATH.format(task_id=task_id), timeout=GET_TIMEOUT_SECONDS)
            except HiAPIError as exc:
                last_error = exc
                if attempt >= attempts or not _is_transient(exc):
                    raise
                sleep(BACKOFF_SECONDS * attempt)
                continue

            body, raw = self._payload(response)
            if response.status_code in RETRYABLE_GET_STATUS and attempt < attempts:
                last_error = self._error_from(response, body, f"HTTP {response.status_code}")
                sleep(BACKOFF_SECONDS * attempt)
                continue
            if response.status_code >= 400:
                error = self._error_from(response, body, f"HTTP {response.status_code}")
                error.task_id = task_id
                raise error
            if not isinstance(body, dict):
                raise HiAPIError(f"HiAPI returned an unexpected response: {_short(raw)}", code="bad_response")
            if body.get("code") not in (None, 200, "200"):
                error = self._error_from(response, body, "task lookup rejected")
                error.task_id = task_id
                raise error
            data = body.get("data")
            if not isinstance(data, dict):
                raise HiAPIError(f"HiAPI response has no data: {_short(raw)}", code="bad_response")
            return data

        raise last_error or HiAPIError("HiAPI task lookup failed", code="get_failed")

    def upload_image(self, filename, content, mime_type="image/png", attempts=2, sleep=time.sleep):
        """POST /v1/uploads (multipart, field `file`). Returns the public URL."""
        files = {"file": (filename, content, mime_type)}
        last_error = None
        for attempt in range(1, max(1, attempts) + 1):
            try:
                response = self._request("POST", UPLOAD_PATH, timeout=UPLOAD_TIMEOUT_SECONDS, files=files)
                break
            except HiAPIError as exc:
                last_error = exc
                if attempt >= attempts or not _is_transient(exc):
                    raise
                sleep(BACKOFF_SECONDS * attempt)
        else:  # pragma: no cover - the loop always breaks or raises
            raise last_error or HiAPIError("upload failed", code="upload_failed")
        body, raw = self._payload(response)
        if response.status_code >= 400:
            raise self._error_from(response, body, f"upload failed (HTTP {response.status_code})")
        url = None
        if isinstance(body, dict):
            data = body.get("data") if isinstance(body.get("data"), dict) else {}
            url = body.get("url") or data.get("url")
        if not url or not str(url).startswith(("http://", "https://")):
            raise HiAPIError(f"Upload returned no URL: {_short(raw)}", code="bad_response")
        return str(url)

    def balance(self):
        """GET /v1/account/balance. Returns the raw `data` object."""
        response = self._request("GET", BALANCE_PATH, timeout=GET_TIMEOUT_SECONDS)
        body, raw = self._payload(response)
        if response.status_code >= 400:
            raise self._error_from(response, body, f"HTTP {response.status_code}")
        if isinstance(body, dict):
            data = body.get("data")
            if isinstance(data, dict):
                return data
            return body
        raise HiAPIError(f"HiAPI returned an unexpected response: {_short(raw)}", code="bad_response")

    def wait_for_task(self, task_id, poll_interval=5.0, timeout=600.0, on_status=None, on_tick=None,
                      sleep=time.sleep, clock=time.time):
        """Poll until the task is terminal. Returns (data, waited_seconds).

        `on_status` fires when the API status changes, `on_tick` on every poll
        (progress display). `timeout` is a local wait budget, not a failure: on
        expiry a TaskTimeout is raised and the caller still gets the task id.
        `timeout=0` reads the task once and returns immediately, `timeout=None`
        or a negative value waits until the task reaches a terminal state.
        """
        started = clock()
        deadline = None if timeout is None or timeout < 0 else started + float(timeout)
        last_status = None
        while True:
            data = self.get_task(task_id)
            status = str(data.get("status") or "").lower()
            if status != last_status:
                last_status = status
                if on_status:
                    on_status(status, data)
            if status in SUCCESS_STATUS:
                return data, clock() - started
            if status in FAILED_STATUS:
                error = data.get("error") if isinstance(data.get("error"), dict) else {}
                message = error.get("message") or error.get("msg") or "generation failed"
                raise HiAPIError(
                    f"HiAPI task {task_id} failed: {_short(message)}"
                    + (f" (code: {error.get('code')})" if error.get("code") else ""),
                    code=str(error.get("code") or "task_failed"),
                    task_id=task_id,
                )
            if deadline is not None and clock() >= deadline:
                raise TaskTimeout(task_id, clock() - started, status)
            if on_tick:
                on_tick(clock() - started, status, data)
            sleep(poll_interval)


def _status_hint(status):
    if status in (401, 403):
        return " Check that the HiAPI API key is valid (https://hiapi.ai/en/dashboard/api-keys)."
    if status == 402:
        return " Insufficient HiAPI balance; top up at https://hiapi.ai/en/dashboard."
    if status == 429:
        return " HiAPI rate limit hit; wait a moment and retry."
    if status == 404:
        return " The task id or model id was not found."
    return ""


def error_text(exc):
    """A message for the ComfyUI node UI, with any API key masked."""
    from . import hiapi_config

    text = hiapi_config.redact(str(exc) or exc.__class__.__name__)
    return f"HiAPI: {text}"
