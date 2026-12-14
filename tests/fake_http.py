"""Shared fakes for the HiAPI client tests (no network, no key)."""

from __future__ import annotations

import json
import pathlib
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


class FakeResponse:
    def __init__(self, status_code=200, body=None, text=None, headers=None):
        self.status_code = status_code
        self._body = body
        self.text = text if text is not None else (json.dumps(body) if body is not None else "")
        self.headers = headers or {}

    def json(self):
        if self._body is None:
            raise ValueError("no JSON body")
        return self._body


class FakeSession:
    """Records calls and replays a scripted list of responses or exceptions."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def request(self, method, url, **kwargs):
        self.calls.append({"method": method, "url": url, **kwargs})
        if not self.responses:
            raise AssertionError(f"unexpected extra request: {method} {url}")
        item = self.responses.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item

    @property
    def idempotency_keys(self):
        return [call["headers"].get("Idempotency-Key") for call in self.calls if call["method"] == "POST"]


def task_body(task_id="task_1", status="success", outputs=None, error=None):
    data = {"taskId": task_id, "status": status}
    if outputs is not None:
        data["output"] = outputs
    if error is not None:
        data["error"] = error
    return {"code": 200, "data": data}
