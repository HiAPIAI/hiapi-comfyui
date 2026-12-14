"""Catalog behaviour: snapshot fallback, model ordering, defaults, image field."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from py import hiapi_catalog as catalog


class CatalogTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.cache_file = Path(self._tmp.name) / "hiapi" / "models_cache.json"
        patcher = mock.patch.object(catalog, "cache_path", return_value=self.cache_file)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_snapshot_ships_the_smoke_models(self):
        ids = catalog.model_ids(catalog.load_snapshot())
        for expected in (
            "flux-2-klein-4b/text-to-image",
            "flux-2-klein-4b/image-to-image",
            "gpt-image-2.5-flare@pro",
            "nano-banana-2",
            "seedance-2.0-mini",
            "qwen-audio-3.1-tts-flash",
        ):
            self.assertIn(expected, ids)

    def test_fetch_failure_falls_back_to_snapshot(self):
        def boom():
            raise ConnectionError("offline")

        loaded = catalog.load_catalog(refresh=True, allow_network=True, fetcher=boom)
        self.assertGreater(len(loaded["models"]), 100)
        self.assertEqual(catalog.catalog_source(), "snapshot")

    def test_fetch_success_writes_cache_and_skips_broken_models(self):
        payload = {
            "models": [
                {"id": "b/model", "category": "video", "availability": "online", "protocol": "tasks", "input": []},
                {"id": "a/model", "category": "image", "availability": "online", "protocol": "tasks", "input": []},
                {"id": "old/model", "category": "image", "availability": "offline", "protocol": "tasks", "input": []},
                {"id": "text/model", "category": "text", "availability": "online", "protocol": "tasks", "input": []},
                {"id": "sync/model", "category": "image", "availability": "online", "protocol": "sync", "input": []},
                {"no_id": True},
            ]
        }
        loaded = catalog.load_catalog(refresh=True, allow_network=True, fetcher=lambda: payload)
        selectable = [m["id"] for m in catalog.selectable_models(loaded)]
        self.assertEqual(selectable, ["a/model", "b/model"])  # online + tasks, image before video
        self.assertTrue(self.cache_file.is_file())
        self.assertEqual(json.loads(self.cache_file.read_text())["models"][0]["id"], "b/model")

    def test_defaults_skip_prompt_seed_and_media_fields(self):
        snapshot = catalog.load_snapshot()
        params = catalog.default_params("flux-2-klein-4b/image-to-image", snapshot)
        self.assertEqual(params["resolution"], "1 MP")
        self.assertEqual(params["aspect_ratio"], "match_input_image")
        self.assertNotIn("prompt", params)
        self.assertNotIn("image_urls", params)
        self.assertNotIn("seed", params)

    def test_image_field_follows_the_model_schema(self):
        snapshot = catalog.load_snapshot()
        self.assertEqual(catalog.image_field("flux-2-klein-4b/image-to-image", snapshot), "image_urls")
        self.assertEqual(catalog.image_field("nano-banana-2", snapshot), "image_input")
        self.assertEqual(catalog.image_field("seedance-2.0-mini", snapshot), "first_frame_url")
        self.assertIsNone(catalog.image_field("flux-2-klein-4b/text-to-image", snapshot))

    def test_required_fields_for_a_video_model(self):
        snapshot = catalog.load_snapshot()
        required = catalog.required_fields("seedance-2.0-mini", snapshot)
        self.assertEqual(sorted(required), ["duration", "prompt", "resolution"])

    def test_stale_disk_cache_is_ignored(self):
        self.cache_file.parent.mkdir(parents=True, exist_ok=True)
        self.cache_file.write_text(json.dumps({"models": [{"id": "cached/model", "category": "image"}]}))
        # A fresh cache is used without the network.
        loaded = catalog.load_catalog(refresh=True, allow_network=False)
        self.assertEqual([m["id"] for m in loaded["models"]], ["cached/model"])


if __name__ == "__main__":
    unittest.main()
