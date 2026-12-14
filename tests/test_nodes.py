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

    def test_reference_image_list_named_input_urls_is_filled(self):
        # gpt-image-2/image-to-image: image_urls is not the field name, input_urls is.
        client = FakeClient()
        with mock.patch.object(nodes.media, "tensor_to_png_bytes", return_value=b"png"):
            inputs = nodes.build_inputs(
                client, "gpt-image-2/image-to-image", "make it a watercolor", {}, 1, mock.Mock()
            )
        self.assertEqual(inputs["input_urls"], ["https://cdn.test/upload1.png"])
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
        self.assertIn("wire an IMAGE input", str(raised.exception))
        self.assertEqual(client.uploads, [])

    def test_video_model_never_gets_the_wired_image_and_asks_for_a_url(self):
        client = FakeClient()
        with mock.patch.object(nodes.media, "tensor_to_png_bytes", return_value=b"png"):
            with self.assertRaises(HiAPIError) as raised:
                nodes.build_inputs(client, "bria-vrmbg-3/video-background-removal", "remove the background",
                                   {}, 0, mock.Mock())
        message = str(raised.exception)
        self.assertIn("video_url", message)
        self.assertIn("video URL", message)
        self.assertIn("params_json", message)
        self.assertNotIn("wire an IMAGE input", message)
        self.assertEqual(client.uploads, [])  # nothing uploaded before the paid request is refused

    def test_image_still_lands_in_the_image_field_next_to_a_required_video(self):
        client = FakeClient()
        with mock.patch.object(nodes.media, "tensor_to_png_bytes", return_value=b"png"):
            inputs = nodes.build_inputs(
                client,
                "happywan/edit-video",
                "make it night",
                {"video_url": "https://cdn.test/clip.mp4"},
                0,
                mock.Mock(),
            )
        self.assertEqual(inputs["video_url"], "https://cdn.test/clip.mp4")
        self.assertEqual(inputs["reference_image_urls"], ["https://cdn.test/upload1.png"])

    def test_audio_url_error_does_not_point_at_the_image_socket(self):
        client = FakeClient()
        with mock.patch.object(nodes.media, "tensor_to_png_bytes", return_value=b"png"):
            with self.assertRaises(HiAPIError) as raised:
                nodes.build_inputs(client, "seed-audio-1.5/stem-separation", "vocals", {"output_format": "wav"},
                                   0, mock.Mock())
        message = str(raised.exception)
        self.assertIn("audio_url", message)
        self.assertIn("audio URL", message)
        self.assertNotIn("'audio_url' (an image", message)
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

    def test_wait_auto_follows_the_model_category(self):
        # -2 = auto: a video model gets 30 minutes, image and audio 10.
        self.assertEqual(nodes._resolve_wait_seconds(nodes.WAIT_AUTO, "seedance-2.0-mini"), 1800)
        self.assertEqual(nodes._resolve_wait_seconds(-2, "flux-2-klein-4b/text-to-image"), 600)
        self.assertEqual(nodes._resolve_wait_seconds(-2, "qwen-audio-3.1-tts-flash"), 600)
        # The result node has no model, so auto means one budget.
        self.assertEqual(nodes._resolve_wait_seconds(nodes.WAIT_AUTO), 900)
        # An unknown model (offline snapshot, brand-new id) still gets a budget.
        self.assertEqual(nodes._resolve_wait_seconds(nodes.WAIT_AUTO, "not-a-real-model"), 600)

    def test_other_wait_values_pass_through(self):
        self.assertEqual(nodes._resolve_wait_seconds(-1), -1)
        self.assertEqual(nodes._resolve_wait_seconds(0), 0)
        self.assertEqual(nodes._resolve_wait_seconds(1200), 1200)
        self.assertEqual(nodes._resolve_wait_seconds(1800, "seedance-2.0-mini"), 1800)
        self.assertEqual(nodes._resolve_wait_seconds(None), 900)  # garbage falls back to auto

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


class SubmitTests(unittest.TestCase):
    def test_submit_splits_the_route_from_the_model_id(self):
        class RecordingClient:
            def __init__(self):
                self.calls = []

            def create_task(self, model, inputs, idempotency_key=None, route=None, **_kwargs):
                self.calls.append({"model": model, "route": route, "key": idempotency_key})
                return "tk-1", idempotency_key

        client = RecordingClient()
        with mock.patch.object(nodes, "_status", lambda node_id, text: None):
            task_id = nodes._submit(client, "gpt-image-2.5-flare@pro", {"prompt": "x"}, None)

        self.assertEqual(task_id, "tk-1")
        self.assertEqual(client.calls[0]["model"], "gpt-image-2.5-flare")
        self.assertEqual(client.calls[0]["route"], "pro")
        self.assertTrue(client.calls[0]["key"])

    def test_submit_without_a_route_sends_none(self):
        class RecordingClient:
            def __init__(self):
                self.calls = []

            def create_task(self, model, inputs, idempotency_key=None, route=None, **_kwargs):
                self.calls.append({"model": model, "route": route})
                return "tk-2", idempotency_key

        client = RecordingClient()
        with mock.patch.object(nodes, "_status", lambda node_id, text: None):
            nodes._submit(client, "flux-2-klein-4b/text-to-image", {"prompt": "x"}, None)
        self.assertEqual(client.calls[0]["model"], "flux-2-klein-4b/text-to-image")
        self.assertIsNone(client.calls[0]["route"])


class WaitTests(unittest.TestCase):
    def test_cancel_reports_the_task_id_and_how_to_get_the_result(self):
        class Interrupt(BaseException):
            pass

        class InterruptingClient:
            def __init__(self):
                self.calls = 0

            def wait_for_task(self, task_id, **kwargs):
                self.calls += 1
                raise Interrupt("interrupted")

        lines = []
        with mock.patch.object(nodes, "_is_interrupt", lambda exc: isinstance(exc, Interrupt)), \
                mock.patch.object(nodes, "_status", lambda node_id, text: lines.append(text)), \
                mock.patch.object(nodes, "_progress_bar", lambda node_id: None):
            with self.assertRaises(HiAPIError) as raised:
                nodes._wait(InterruptingClient(), "tk-cancel-1", 600, None)

        message = str(raised.exception)
        self.assertIn("tk-cancel-1", message)
        self.assertIn("Get Task Result", message)
        self.assertEqual(raised.exception.task_id, "tk-cancel-1")
        # The same text must reach the console and the node, not only the exception.
        self.assertTrue(any("tk-cancel-1" in line for line in lines))

    def test_a_real_error_is_not_masked(self):
        class BoomClient:
            def wait_for_task(self, task_id, **kwargs):
                raise HiAPIError("upstream broke", task_id=task_id)

        with mock.patch.object(nodes, "_progress_bar", lambda node_id: None):
            with self.assertRaises(HiAPIError) as raised:
                nodes._wait(BoomClient(), "tk-boom", 600, None)
        self.assertIn("upstream broke", str(raised.exception))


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

    def test_a_failed_download_says_the_link_expired_when_it_did(self):
        data = {
            "status": "success",
            "output": [{"url": "https://cdn.test/a.png", "type": "image", "expireAt": 1_700_000_000}],
        }
        with mock.patch.object(nodes.media, "download_to_temp", side_effect=RuntimeError("HTTP 404")):
            with self.assertRaises(HiAPIError) as raised:
                nodes.build_outputs(data, "t-12", {"image"})
        message = str(raised.exception)
        self.assertIn("expired", message)
        self.assertIn("2023-11-14", message)  # a real timestamp from the API, in UTC
        self.assertIn("persistent", message)
        self.assertNotIn("Get Task Result", message)  # re-reading an expired link cannot help

    def test_an_unexpired_failed_download_still_points_at_get_task_result(self):
        future = int(__import__("time").time()) + 3600
        data = {
            "status": "success",
            "output": [{"url": "https://cdn.test/a.png", "type": "image", "expireAt": future}],
        }
        with mock.patch.object(nodes.media, "download_to_temp", side_effect=RuntimeError("TLS reset")):
            with self.assertRaises(HiAPIError) as raised:
                nodes.build_outputs(data, "t-13", {"image"})
        self.assertIn("Get Task Result", str(raised.exception))

    def test_download_failure_points_at_the_task_id_instead_of_a_blank_image(self):
        data = {"status": "success", "output": [{"url": "https://cdn.test/a.png", "type": "image"}]}
        with mock.patch.object(nodes.media, "download_to_temp", side_effect=RuntimeError("TLS reset")):
            with self.assertRaises(HiAPIError) as raised:
                nodes.build_outputs(data, "t-11", {"image"})
        self.assertIn("t-11", str(raised.exception))
        self.assertIn("Get Task Result", str(raised.exception))


def _fake_response(content=b"png-bytes", content_type="image/png"):
    response = mock.Mock()
    response.headers = {"Content-Type": content_type}
    response.iter_content.return_value = [content]
    response.raise_for_status.return_value = None
    response.close.return_value = None
    return response


class DownloadTests(unittest.TestCase):
    def test_a_flaky_download_is_retried(self):
        calls = []

        def fake_get(*args, **kwargs):
            calls.append(args)
            if len(calls) < 3:
                raise OSError("SSL: UNEXPECTED_EOF_WHILE_READING")
            return _fake_response()

        with mock.patch.object(nodes.media.requests, "get", side_effect=fake_get), \
                mock.patch.object(nodes.media.time, "sleep", lambda _s: None):
            path = nodes.media.download_to_temp("https://cdn.test/a.png", "image", "hiapi_test")
        self.assertEqual(len(calls), 3)
        self.assertTrue(path.is_file())
        self.assertEqual(path.read_bytes(), b"png-bytes")
        path.unlink(missing_ok=True)

    def test_a_download_that_keeps_failing_raises(self):
        with mock.patch.object(nodes.media.requests, "get", side_effect=OSError("down")), \
                mock.patch.object(nodes.media.time, "sleep", lambda _s: None):
            with self.assertRaises(RuntimeError):
                nodes.media.download_to_temp("https://cdn.test/a.png", "image", "hiapi_test")


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def time(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


class HeartbeatTests(unittest.TestCase):
    def _waiter(self, budget=1800):
        clock = FakeClock()
        lines = []
        status_patch = mock.patch.object(nodes, "_status", lambda node_id, text: lines.append(text))
        status_patch.start()
        self.addCleanup(status_patch.stop)
        bar_patch = mock.patch.object(nodes, "_progress_bar", lambda node_id: None)
        bar_patch.start()
        self.addCleanup(bar_patch.stop)
        on_status, on_tick = nodes._waiter(None, "t-1", budget, clock=clock.time)
        return clock, lines, on_status, on_tick

    def test_status_line_repeats_every_30_seconds_without_a_state_change(self):
        clock, lines, on_status, on_tick = self._waiter()
        on_status("handling", {})
        self.assertEqual(lines, ["HiAPI task t-1: handling (0s)"])

        clock.advance(31)  # a 30s heartbeat, not one per 5s poll
        on_tick(31, "handling", {})
        self.assertEqual(lines[1], "HiAPI task t-1: handling (31s)")

        clock.advance(30)
        on_tick(61, "handling", {})
        self.assertEqual(lines[2], "HiAPI task t-1: handling (1m01s)")

        # A real state change prints at once and restarts the 30s timer.
        on_status("archiving", {})
        self.assertEqual(lines[3], "HiAPI task t-1: archiving (1m01s)")
        clock.advance(20)
        on_tick(81, "archiving", {})
        self.assertEqual(len(lines), 4)
        clock.advance(11)
        on_tick(92, "archiving", {})
        self.assertEqual(len(lines), 5)

    def test_polls_inside_the_heartbeat_window_stay_silent(self):
        clock, lines, on_status, on_tick = self._waiter()
        on_status("handling", {})
        for _ in range(5):  # five 5s polls = 25s
            clock.advance(5)
            on_tick(clock.now, "handling", {})
        self.assertEqual(len(lines), 1)

    def test_elapsed_formatting(self):
        self.assertEqual(nodes._format_elapsed(0), "0s")
        self.assertEqual(nodes._format_elapsed(45), "45s")
        self.assertEqual(nodes._format_elapsed(330), "5m30s")
        self.assertEqual(nodes._format_elapsed(3725), "1h02m05s")


class NodeShapeTests(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch.object(catalog, "load_catalog", lambda *a, **k: catalog.load_snapshot())
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_task_node_contract(self):
        spec = nodes.HiAPITask.INPUT_TYPES()
        self.assertIn("model", spec["required"])
        # The key must never be a node input: it would land in the workflow.
        self.assertNotIn("api_key", spec["required"])
        self.assertNotIn("api_key", spec.get("optional", {}))
        self.assertIn("image", spec["optional"])
        self.assertEqual(set(nodes.HiAPITask.RETURN_NAMES), {"output_url", "image", "video", "audio", "task_id"})
        models = spec["required"]["model"][0]
        self.assertIn("flux-2-klein-4b/text-to-image", models)
        # Grouped by category: image models come before video and audio ones.
        first_video = next(i for i, m in enumerate(models) if catalog.get_model(m)["category"] == "video")
        last_image = max(i for i, m in enumerate(models) if catalog.get_model(m)["category"] == "image")
        self.assertLess(last_image, first_video)

    def test_seed_control_after_generate_stays_fixed(self):
        # A randomize default would make every queue a new paid generation.
        seed = nodes.HiAPITask.INPUT_TYPES()["required"]["seed"][1]
        self.assertEqual(seed["control_after_generate"], "fixed")
        self.assertIn("cache", seed["tooltip"])

    def test_wait_widget_defaults_to_auto(self):
        for node in (nodes.HiAPITask, nodes.HiAPIGetTaskResult):
            widget = node.INPUT_TYPES()["required"]["wait_timeout_seconds"]
            self.assertEqual(widget[1]["default"], -2)
            self.assertEqual(widget[1]["min"], -2)
            self.assertIn("auto", widget[1]["tooltip"])

    def test_get_result_node_contract(self):
        spec = nodes.HiAPIGetTaskResult.INPUT_TYPES()
        self.assertEqual(set(spec["required"]), {"task_id", "wait_timeout_seconds"})
        self.assertEqual(nodes.HiAPIGetTaskResult.RETURN_NAMES, nodes.HiAPITask.RETURN_NAMES)


if __name__ == "__main__":
    unittest.main()
