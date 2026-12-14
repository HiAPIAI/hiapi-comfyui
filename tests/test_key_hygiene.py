"""Key hygiene: reject unusable keys and never echo them in errors or logs."""

from __future__ import annotations

import contextlib
import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import requests

from fake_http import FakeResponse, FakeSession

from py import hiapi_config as config
from py import hiapi_nodes as nodes
from py.hiapi_api import HiAPIClient, HiAPIError, error_text, resolve_api_key

GOOD_KEY = "hk-1234567890abcdef"
BAD_KEY = "hk-12345678\n90abcdef"  # a copy-paste newline inside the key


class KeyValidationTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        path = Path(self._tmp.name) / "hiapi" / "config.json"
        patcher = mock.patch.object(config, "config_path", lambda: path)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.path = path
        env_patcher = mock.patch.dict(os.environ, {}, clear=False)
        env_patcher.start()
        self.addCleanup(env_patcher.stop)
        os.environ.pop("HIAPI_API_KEY", None)
        config._remember("")
        self.addCleanup(config._remember, "")

    def test_validate_strips_and_accepts_a_normal_key(self):
        self.assertEqual(config.validate_api_key(f"  {GOOD_KEY}\n"), GOOD_KEY)
        self.assertEqual(config.validate_api_key(""), "")

    def test_a_key_with_an_inner_newline_is_rejected_without_echoing_it(self):
        for bad in (BAD_KEY, "hk-12345678 90abcdef", "hk-12345678\tabcdef", "hk-abcdefgh\u00e9"):
            with self.assertRaises(ValueError) as raised:
                config.validate_api_key(bad)
            message = str(raised.exception)
            self.assertNotIn("12345678", message)
            self.assertNotIn(bad.strip(), message)
            self.assertIn("whitespace", message)

    def test_saving_a_bad_key_writes_nothing(self):
        with self.assertRaises(ValueError):
            config.save_api_key(BAD_KEY)
        self.assertFalse(self.path.exists())

    def test_resolve_refuses_an_environment_key_with_a_newline(self):
        os.environ["HIAPI_API_KEY"] = BAD_KEY
        with self.assertRaises(HiAPIError) as raised:
            resolve_api_key()
        message = str(raised.exception)
        self.assertEqual(raised.exception.code, "bad_api_key_format")
        self.assertNotIn("90abcdef", message)
        self.assertNotIn("hk-12345678", message)

    def test_resolve_refuses_a_stored_key_with_a_newline(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text('{"api_key": "hk-12345678\\n90abcdef"}')
        with self.assertRaises(HiAPIError) as raised:
            resolve_api_key()
        self.assertNotIn("90abcdef", str(raised.exception))

    def test_a_requests_header_error_does_not_leak_the_key(self):
        # This is the exact leak Codex reproduced: requests echoes the header.
        os.environ["HIAPI_API_KEY"] = GOOD_KEY
        session = FakeSession([requests.exceptions.InvalidHeader(
            "Invalid leading whitespace in header value: 'Bearer " + GOOD_KEY + "'")])
        client = HiAPIClient("", base_url="https://api.example.test", session=session)
        with self.assertRaises(HiAPIError) as raised:
            client.create_task("m", {"prompt": "x"}, sleep=lambda _s: None)
        message = str(raised.exception)
        self.assertNotIn(GOOD_KEY, message)
        self.assertIn("hk-\u2026cdef", message)

    def test_upstream_error_bodies_are_redacted(self):
        os.environ["HIAPI_API_KEY"] = GOOD_KEY
        session = FakeSession([FakeResponse(400, {"code": 400,
                                                  "message": f"bad key {GOOD_KEY} in Authorization"})])
        client = HiAPIClient("", base_url="https://api.example.test", session=session)
        with self.assertRaises(HiAPIError) as raised:
            client.create_task("m", {"prompt": "x"}, sleep=lambda _s: None)
        self.assertNotIn(GOOD_KEY, str(raised.exception))
        self.assertIn("hk-\u2026cdef", str(raised.exception))

    def test_error_text_and_node_status_are_redacted(self):
        os.environ["HIAPI_API_KEY"] = GOOD_KEY
        self.assertNotIn(GOOD_KEY, error_text(f"boom {GOOD_KEY}"))
        self.assertIn("hk-\u2026cdef", error_text(f"boom {GOOD_KEY}"))

        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            nodes._status(None, f"submitting with {GOOD_KEY}")
        self.assertNotIn(GOOD_KEY, buffer.getvalue())
        self.assertIn("hk-\u2026cdef", buffer.getvalue())

    def test_masking_short_values_does_not_reveal_them(self):
        self.assertEqual(config.mask_key("abc"), config.MASK)
        self.assertEqual(config.mask_key(GOOD_KEY), "hk-\u2026cdef")


if __name__ == "__main__":
    unittest.main()
