"""API key storage: outside workflows, mode 600, never echoed back."""

from __future__ import annotations

import json
import os
import stat
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from py import hiapi_config as config
from py.hiapi_api import HiAPIError, resolve_api_key


class ConfigTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.path = Path(self._tmp.name) / "hiapi" / "config.json"
        patcher = mock.patch.object(config, "config_path", lambda: self.path)
        patcher.start()
        self.addCleanup(patcher.stop)
        env_patcher = mock.patch.dict(os.environ, {}, clear=False)
        env_patcher.start()
        self.addCleanup(env_patcher.stop)
        os.environ.pop("HIAPI_API_KEY", None)

    def test_save_writes_owner_only_file_and_only_masks_in_the_status(self):
        status = config.save_api_key("hk-1234567890abcdef")
        self.assertEqual(status, {"configured": True, "source": "settings", "last4": "cdef"})
        self.assertNotIn("hk-1234567890abcdef", str(status))

        mode = stat.S_IMODE(self.path.stat().st_mode)
        self.assertEqual(mode, 0o600)
        self.assertIn("hk-1234567890abcdef", self.path.read_text())
        self.assertEqual(config.stored_api_key(), "hk-1234567890abcdef")

    def test_saved_key_survives_a_reload_of_the_file(self):
        config.save_api_key("hk-second-key-0000")
        self.assertEqual(config.load_config()["api_key"], "hk-second-key-0000")
        self.assertEqual(config.stored_api_key(), "hk-second-key-0000")

    def test_a_stale_world_readable_tmp_is_replaced_not_reused(self):
        # A crashed run can leave a 0644 tmp (or a symlink) behind; os.open with
        # O_CREAT alone would keep that mode and expose the new key.
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text("old garbage with a key from a previous run")
        os.chmod(tmp, 0o644)

        status = config.save_api_key("hk-1234567890abcdef")

        self.assertTrue(status["configured"])
        self.assertEqual(stat.S_IMODE(self.path.stat().st_mode), 0o600)
        self.assertFalse(tmp.exists())
        stored = json.loads(self.path.read_text())["api_key"]
        self.assertEqual(stored, "hk-1234567890abcdef")
        self.assertNotIn("old garbage", self.path.read_text())

    def test_a_stale_tmp_that_cannot_be_removed_does_not_reuse_it(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.mkdir()  # a directory in the way is at least not readable as a file
        tmp.joinpath("blocker").write_text("x")
        with self.assertRaises(OSError):
            config.save_api_key("hk-1234567890abcdef")
        self.assertFalse(self.path.exists())
        self.assertFalse(tmp.joinpath("blocker").read_text().startswith("hk-"))

    def test_clear_removes_the_file_and_the_status(self):
        config.save_api_key("hk-clear-me-1234")
        status = config.save_api_key("")
        self.assertEqual(status, {"configured": False, "source": "none", "last4": None})
        self.assertFalse(self.path.exists())
        self.assertEqual(config.stored_api_key(), "")

    def test_environment_wins_over_the_stored_key(self):
        config.save_api_key("hk-from-settings")
        os.environ["HIAPI_API_KEY"] = "hk-from-env-0000"
        try:
            self.assertEqual(config.masked_status()["source"], "env")
            self.assertEqual(resolve_api_key(), "hk-from-env-0000")
        finally:
            os.environ.pop("HIAPI_API_KEY", None)
        # Without the environment variable the stored key is used.
        self.assertEqual(config.masked_status(), {"configured": True, "source": "settings", "last4": "ings"})
        self.assertEqual(resolve_api_key(), "hk-from-settings")

    def test_no_key_anywhere_is_a_clear_error(self):
        with self.assertRaises(HiAPIError) as raised:
            resolve_api_key()
        self.assertIn("HIAPI_API_KEY", str(raised.exception))
        self.assertIn("Settings", str(raised.exception))

    def test_a_broken_config_file_is_not_fatal(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text("{not json")
        self.assertEqual(config.stored_api_key(), "")
        self.assertEqual(config.masked_status()["configured"], False)


if __name__ == "__main__":
    unittest.main()
