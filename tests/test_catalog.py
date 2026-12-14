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

    def test_split_route_turns_the_catalog_spelling_into_a_top_level_route(self):
        self.assertEqual(catalog.split_route("gpt-image-2.5-flare@pro"), ("gpt-image-2.5-flare", "pro"))
        self.assertEqual(catalog.split_route("gpt-image-2/text-to-image@ext"),
                         ("gpt-image-2/text-to-image", "ext"))
        self.assertEqual(catalog.split_route("flux-2-klein-4b/text-to-image"),
                         ("flux-2-klein-4b/text-to-image", None))
        self.assertEqual(catalog.split_route(""), ("", None))
        self.assertEqual(catalog.split_route("@weird"), ("@weird", None))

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

    def test_image_field_never_points_at_a_video_or_audio_url(self):
        snapshot = catalog.load_snapshot()
        # Only non-image media is required: no image socket may be advertised.
        for model_id in (
            "bria-vrmbg-3/video-background-removal",
            "kling-3.0-omni/transformation",
            "seedance-2.5/reference-to-video",
            "wan2.7-video/text-to-video",
            "seed-audio-1.5/stem-separation",
        ):
            field = catalog.image_field(model_id, snapshot)
            if model_id == "seedance-2.5/reference-to-video":
                # This one really does take reference images, next to a required video.
                self.assertEqual(field, "reference_image_urls")
            else:
                self.assertIsNone(field, model_id)
        # gpt-image-2/image-to-image calls its reference images `input_urls`.
        self.assertEqual(catalog.image_field("gpt-image-2/image-to-image", snapshot), "input_urls")
        # A real image field next to a required video/audio link is still filled.
        self.assertEqual(catalog.image_field("happywan/edit-video", snapshot), "reference_image_urls")
        self.assertEqual(catalog.image_field("ltx-2.5-fast/audio-to-video", snapshot), "image_url")
        self.assertEqual(catalog.image_field("flux-1-fill-pro", snapshot), "image")
        self.assertEqual(catalog.image_field("google-virtual-try-on", snapshot), "person_image_url")

    def test_is_image_field_judges_by_name_and_type(self):
        self.assertTrue(catalog.is_image_field({"name": "image_urls", "type": "string[]"}))
        self.assertTrue(catalog.is_image_field({"name": "first_frame_url", "type": "string"}))
        self.assertTrue(catalog.is_image_field({"name": "mask_url", "type": "string"}))
        self.assertTrue(catalog.is_image_field({"name": "reference_image_urls", "type": "string[]"}))
        self.assertFalse(catalog.is_image_field({"name": "video_url", "type": "string"}))
        self.assertFalse(catalog.is_image_field({"name": "video_urls", "type": "string[]"}))
        self.assertFalse(catalog.is_image_field({"name": "audio_url", "type": "string"}))
        self.assertFalse(catalog.is_image_field({"name": "reference_video_urls", "type": "string[]"}))
        self.assertFalse(catalog.is_image_field({"name": "reference_audio_urls", "type": "string[]"}))
        self.assertFalse(catalog.is_image_field({"name": "image_prompt", "type": "string"}))
        self.assertFalse(catalog.is_image_field({"name": "image_size", "type": "enum"}))
        self.assertFalse(catalog.is_image_field({"name": "keyframes", "type": "array"}))
        # The one deliberate exception: gpt-image-2's reference image list.
        self.assertTrue(catalog.is_image_field({"name": "input_urls", "type": "string[]"}))

    def test_input_urls_is_the_only_odd_image_field_name_in_the_snapshot(self):
        snapshot = catalog.load_snapshot()
        owners = [
            model["id"]
            for model in catalog.selectable_models(snapshot)
            if any(str(f.get("name")) == "input_urls" for f in model.get("input") or [])
        ]
        self.assertEqual(owners, ["gpt-image-2/image-to-image"])

    def test_no_video_or_audio_url_field_in_the_snapshot_is_treated_as_an_image(self):
        snapshot = catalog.load_snapshot()
        for model in catalog.selectable_models(snapshot):
            for field in model.get("input") or []:
                name = str(field.get("name") or "")
                if "video" in name or "audio" in name or "subtitle" in name:
                    self.assertFalse(catalog.is_image_field(field), f"{model['id']}:{name}")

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
