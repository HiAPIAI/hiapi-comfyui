"""Node behaviour: request building, guard rails, and result conversion."""

from __future__ import annotations

import unittest
from unittest import mock

from fake_http import task_body

from py import hiapi_catalog as catalog
from py import hiapi_nodes as nodes
from py.hiapi_api import HiAPIError


class FakeClient:
    def __init__(self):
        self.uploads = []
        self.created = []

    def upload_image(self, filename, content, mime_type="image/png"):
        self.uploads.append({"filename": filename, "mime_type": mime_type, "size": len(content)})
        return f"https://cdn.test/upload{len(self.uploads)}.png"

    def create_task(self, model, inputs, idempotency_key=None, **_kwargs):
        self.created.append({"model": model, "inputs": inputs, "key": idempotency_key})
        return "task-1", idempotency_key


class BuildInputsTests(unittest.TestCase):
    def setUp(self):
        # Keep the catalog deterministic: the shipped snapshot, no network.
        patcher = mock.patch.object(catalog, "load_catalog", lambda *a, **k: catalog.load_snapshot())
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_text_to_image_uses_defaults_and_prompt(self):
        client = FakeClient()
        inputs = nodes.build_inputs(client, "flux-2-klein-4b/text-to-image", "a red fox", {}, 42, None)
        self.assertEqual(inputs["prompt"], "a red fox")
        self.assertEqual(inputs["seed"], 42)
        self.assertEqual(inputs["resolution"], "1 MP")  # schema default
        self.assertEqual(client.uploads, [])

    def test_user_params_override_defaults(self):
        client = FakeClient()
        inputs = nodes.build_inputs(
            client, "flux-2-klein-4b/text-to-image", "fox", {"resolution": "0.25 MP", "aspect_ratio": "3:4"}, 7, None
        )
        self.assertEqual(inputs["resolution"], "0.25 MP")
        self.assertEqual(inputs["aspect_ratio"], "3:4")

    def test_image_is_uploaded_into_the_image_urls_list(self):
        client = FakeClient()
        fake_image = mock.Mock()
        with mock.patch.object(nodes.media, "tensor_to_png_bytes", return_value=b"png"):
            inputs = nodes.build_inputs(client, "flux-2-klein-4b/image-to-image", "same fox", {}, 1, fake_image)
        self.assertEqual(inputs["image_urls"], ["https://cdn.test/upload1.png"])
        self.assertEqual(len(client.uploads), 1)

    def test_string_image_field_is_scalar(self):
        client = FakeClient()
        with mock.patch.object(nodes.media, "tensor_to_png_bytes", return_value=b"png"):
            inputs = nodes.build_inputs(client, "seedance-2.0-mini", "waves", {"duration": 4, "resolution": "480p"},
                                       1, mock.Mock())
        self.assertEqual(inputs["first_frame_url"], "https://cdn.test/upload1.png")

    def test_audio_model_text_field(self):
        client = FakeClient()
        inputs = nodes.build_inputs(client, "qwen-audio-3.1-tts-flash", "hello there", {}, 0, None)
        self.assertEqual(inputs["text"], "hello there")
        self.assertNotIn("prompt", inputs)

    def test_missing_required_image_is_reported_before_any_request(self):
        client = FakeClient()
        with self.assertRaises(HiAPIError) as raised:
            nodes.build_inputs(client, "flux-2-klein-4b/image-to-image", "edit", {}, 0, None)
        self.assertIn("image_urls", str(raised.exception))
        self.assertEqual(client.uploads, [])

    def test_invalid_enum_is_rejected_with_the_allowed_values(self):
        client = FakeClient()
        with self.assertRaises(HiAPIError) as raised:
            nodes.build_inputs(client, "flux-2-klein-4b/text-to-image", "x", {"resolution": "0.1 MP"}, 0, None)
        self.assertIn("0.25 MP", str(raised.exception))

    def test_params_json_must_be_an_object(self):
        with self.assertRaises(HiAPIError):
            nodes._parse_params("[1, 2]")
        with self.assertRaises(HiAPIError):
            nodes._parse_params("{not json}")
        self.assertEqual(nodes._parse_params("  "), {})


class GuardRailTests(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch.object(catalog, "load_catalog", lambda *a, **k: catalog.load_snapshot())
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_invalid_enum_is_rejected_before_a_paid_request(self):
        with self.assertRaises(HiAPIError) as raised:
            nodes._check_enums("flux-2-klein-4b/text-to-image", {"resolution": "12 MP"})
        self.assertIn("Allowed", str(raised.exception))

    def test_valid_enum_list_value_passes(self):
        nodes._check_enums("nano-banana-2", {"output_format": ["png"]})

    def test_linked_outputs_reads_the_prompt_graph(self):
        graph = {
            "1": {"inputs": {"model": "m"}},
            "2": {"inputs": {"image": ["1", 1], "task": ["1", 4]}},
        }
        self.assertEqual(nodes._linked_outputs(graph, "1"), {"image"})
        self.assertEqual(nodes._linked_outputs(None, "1"), {"image", "video", "audio"})


class BuildOutputsTests(unittest.TestCase):
    def test_urls_are_joined_and_media_is_only_downloaded_when_linked(self):
        data = task_body(
            "t-9",
            "success",
            outputs=[
                {"url": "https://cdn.test/a.png", "type": "image"},
                {"url": "https://cdn.test/b.jpg", "type": "image"},
                {"url": "https://cdn.test/c.mp4", "type": "video"},
            ],
        )["data"]
        with mock.patch.object(nodes.media, "download_to_temp", side_effect=lambda url, kind, prefix: f"/tmp/{kind}") as dl, \
                mock.patch.object(nodes.media, "image_files_to_tensor", return_value="image-batch"), \
                mock.patch.object(nodes.media, "video_value_from_file", return_value="video-value"):
            output_url, image, video, audio, task_id = nodes.build_outputs(data, "t-9", {"image"})
        self.assertEqual(output_url, "https://cdn.test/a.png\nhttps://cdn.test/b.jpg\nhttps://cdn.test/c.mp4")
        self.assertEqual(image, "image-batch")
        self.assertIsNone(video)
        self.assertIsNone(audio)
        self.assertEqual(task_id, "t-9")
        downloaded = [call.args[1] for call in dl.call_args_list]
        self.assertEqual(downloaded, ["image", "image"])

    def test_no_outputs_is_not_an_error(self):
        output_url, image, video, audio, task_id = nodes.build_outputs({"status": "success"}, "t-10")
        self.assertEqual(output_url, "")
        self.assertIsNone(image)
        self.assertIsNone(video)
        self.assertIsNone(audio)
        self.assertEqual(task_id, "t-10")


class NodeShapeTests(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch.object(catalog, "load_catalog", lambda *a, **k: catalog.load_snapshot())
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_task_node_contract(self):
        spec = nodes.HiAPITask.INPUT_TYPES()
        self.assertIn("model", spec["required"])
        self.assertIn("image", spec["optional"])
        self.assertEqual(set(nodes.HiAPITask.RETURN_NAMES), {"output_url", "image", "video", "audio", "task_id"})
        models = spec["required"]["model"][0]
        self.assertIn("flux-2-klein-4b/text-to-image", models)
        # Grouped by category: image models come before video and audio ones.
        first_video = next(i for i, m in enumerate(models) if catalog.get_model(m)["category"] == "video")
        last_image = max(i for i, m in enumerate(models) if catalog.get_model(m)["category"] == "image")
        self.assertLess(last_image, first_video)

    def test_get_result_node_contract(self):
        spec = nodes.HiAPIGetTaskResult.INPUT_TYPES()
        self.assertEqual(set(spec["required"]), {"api_key", "task_id", "wait_timeout_seconds"})
        self.assertEqual(nodes.HiAPIGetTaskResult.RETURN_NAMES, nodes.HiAPITask.RETURN_NAMES)


if __name__ == "__main__":
    unittest.main()
