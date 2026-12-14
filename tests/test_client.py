"""Client behaviour: create, poll, failure, timeout, idempotent retries."""

from __future__ import annotations

import unittest

import requests

from fake_http import FakeResponse, FakeSession, task_body

from py.hiapi_api import HiAPIClient, HiAPIError, TaskTimeout, resolve_api_key


def make_client(session):
    return HiAPIClient("hk-test-key", base_url="https://api.example.test", session=session)


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def sleep(self, seconds):
        self.now += seconds

    def time(self):
        return self.now


class CreateTaskTests(unittest.TestCase):
    def test_create_polls_to_success(self):
        session = FakeSession(
            [
                FakeResponse(200, {"code": 200, "data": {"taskId": "t-1"}}),
                FakeResponse(200, task_body("t-1", "queued")),
                FakeResponse(200, task_body("t-1", "handling")),
                FakeResponse(
                    200,
                    task_body("t-1", "success", outputs=[{"url": "https://cdn.test/a.png", "type": "image"}]),
                ),
            ]
        )
        client = make_client(session)
        clock = FakeClock()
        seen = []
        task_id, key = client.create_task("m", {"prompt": "hi"}, sleep=clock.sleep)
        data, waited = client.wait_for_task(
            task_id, poll_interval=5, timeout=600, on_status=lambda s, d: seen.append(s),
            sleep=clock.sleep, clock=clock.time,
        )

        self.assertEqual(task_id, "t-1")
        self.assertEqual(len(key), 36)
        self.assertEqual(data["status"], "success")
        self.assertEqual(data["output"][0]["url"], "https://cdn.test/a.png")
        self.assertEqual(seen, ["queued", "handling", "success"])
        self.assertEqual(waited, 10)
        self.assertEqual(session.calls[0]["url"], "https://api.example.test/v1/tasks")
        self.assertEqual(session.calls[0]["json"]["input"], {"prompt": "hi"})
        self.assertEqual(session.calls[0]["headers"]["Authorization"], "Bearer hk-test-key")
        self.assertEqual(session.calls[1]["url"], "https://api.example.test/v1/tasks/t-1")

    def test_failed_task_raises_with_api_message(self):
        session = FakeSession(
            [
                FakeResponse(200, {"code": 200, "data": {"taskId": "t-2"}}),
                FakeResponse(200, task_body("t-2", "fail", error={"code": "CONTENT_REJECTED", "message": "prompt rejected"})),
            ]
        )
        client = make_client(session)
        client.create_task("m", {"prompt": "x"}, sleep=lambda _s: None)
        with self.assertRaises(HiAPIError) as raised:
            client.wait_for_task("t-2", sleep=lambda _s: None)
        self.assertIn("prompt rejected", str(raised.exception))
        self.assertEqual(raised.exception.task_id, "t-2")

    def test_wait_timeout_keeps_task_id(self):
        session = FakeSession(
            [
                FakeResponse(200, {"code": 200, "data": {"taskId": "t-3"}}),
                FakeResponse(200, task_body("t-3", "handling")),
                FakeResponse(200, task_body("t-3", "handling")),
                FakeResponse(200, task_body("t-3", "handling")),
            ]
        )
        client = make_client(session)
        clock = FakeClock()
        client.create_task("m", {"prompt": "x"}, sleep=clock.sleep)
        with self.assertRaises(TaskTimeout) as raised:
            client.wait_for_task("t-3", poll_interval=5, timeout=10, sleep=clock.sleep, clock=clock.time)
        self.assertEqual(raised.exception.task_id, "t-3")
        self.assertIn("Get Task Result", str(raised.exception))

    def test_zero_timeout_reads_the_task_once(self):
        session = FakeSession([FakeResponse(200, task_body("t-7", "handling"))])
        client = make_client(session)
        clock = FakeClock()
        with self.assertRaises(TaskTimeout) as raised:
            client.wait_for_task("t-7", poll_interval=5, timeout=0, sleep=clock.sleep, clock=clock.time)
        self.assertEqual(len(session.calls), 1)
        self.assertEqual(raised.exception.task_id, "t-7")
        self.assertEqual(clock.now, 0)  # it never slept

    def test_negative_timeout_waits_until_the_task_finishes(self):
        session = FakeSession(
            [
                FakeResponse(200, task_body("t-8", "queued")),
                FakeResponse(200, task_body("t-8", "handling")),
                FakeResponse(200, task_body("t-8", "success", outputs=[])),
            ]
        )
        client = make_client(session)
        clock = FakeClock()
        data, waited = client.wait_for_task("t-8", poll_interval=5, timeout=-1,
                                            sleep=clock.sleep, clock=clock.time)
        self.assertEqual(data["status"], "success")
        self.assertEqual(waited, 10)

    def test_submit_409_is_retried_with_the_same_idempotency_key(self):
        session = FakeSession(
            [
                FakeResponse(409, {"code": 409, "message": "task already being created"}),
                FakeResponse(200, {"code": 200, "data": {"taskId": "t-4"}}),
            ]
        )
        client = make_client(session)
        task_id, _key = client.create_task("m", {"prompt": "x"}, sleep=lambda _s: None)
        self.assertEqual(task_id, "t-4")
        keys = session.idempotency_keys
        self.assertEqual(len(keys), 2)
        self.assertEqual(keys[0], keys[1])
        self.assertTrue(keys[0])

    def test_network_error_reuses_the_idempotency_key(self):
        session = FakeSession(
            [
                requests.exceptions.ConnectionError("connection reset"),
                requests.exceptions.Timeout("read timed out"),
                FakeResponse(200, {"code": 200, "data": {"taskId": "t-5"}}),
            ]
        )
        client = make_client(session)
        task_id, key = client.create_task("m", {"prompt": "x"}, sleep=lambda _s: None)
        self.assertEqual(task_id, "t-5")
        self.assertEqual(set(session.idempotency_keys), {key})

    def test_route_is_sent_as_a_top_level_field(self):
        session = FakeSession([FakeResponse(200, {"code": 200, "data": {"taskId": "t-route"}})])
        client = make_client(session)
        client.create_task("gpt-image-2.5-flare", {"prompt": "x"}, route="pro", sleep=lambda _s: None)
        body = session.calls[0]["json"]
        self.assertEqual(body["model"], "gpt-image-2.5-flare")
        self.assertEqual(body["route"], "pro")

    def test_no_route_field_when_the_model_has_no_route(self):
        session = FakeSession([FakeResponse(200, {"code": 200, "data": {"taskId": "t-plain"}})])
        client = make_client(session)
        client.create_task("flux-2-klein-4b/text-to-image", {"prompt": "x"}, sleep=lambda _s: None)
        self.assertNotIn("route", session.calls[0]["json"])

    def test_422_is_not_retried(self):
        session = FakeSession(
            [FakeResponse(422, {"code": 422, "message": "input.image_urls is required"})]
        )
        client = make_client(session)
        with self.assertRaises(HiAPIError) as raised:
            client.create_task("m", {"prompt": "x"}, sleep=lambda _s: None)
        self.assertEqual(len(session.calls), 1)
        self.assertIn("image_urls is required", str(raised.exception))

    def test_exhausted_retries_report_the_key(self):
        session = FakeSession([requests.exceptions.ConnectionError("boom") for _ in range(3)])
        client = make_client(session)
        with self.assertRaises(HiAPIError):
            client.create_task("m", {"prompt": "x"}, sleep=lambda _s: None)
        self.assertEqual(len(session.calls), 3)
        self.assertEqual(len(set(session.idempotency_keys)), 1)

    def test_api_key_missing_or_from_environment(self):
        import os

        from unittest import mock

        from py import hiapi_config

        patcher = mock.patch.object(hiapi_config, "stored_api_key", lambda: "")
        patcher.start()
        self.addCleanup(patcher.stop)
        original = os.environ.pop("HIAPI_API_KEY", None)
        if original is not None:  # put a developer's live key back for later tests
            self.addCleanup(os.environ.__setitem__, "HIAPI_API_KEY", original)
        with self.assertRaises(HiAPIError):
            resolve_api_key("")
        os.environ["HIAPI_API_KEY"] = "hk-from-env"
        try:
            self.assertEqual(resolve_api_key(""), "hk-from-env")
            self.assertEqual(resolve_api_key("  hk-node-1234  "), "hk-node-1234")
        finally:
            os.environ.pop("HIAPI_API_KEY", None)


class GetTaskTests(unittest.TestCase):
    def test_get_task_retries_a_transient_500_then_returns_data(self):
        session = FakeSession(
            [
                FakeResponse(503, {"code": 503, "message": "upstream busy"}),
                FakeResponse(200, task_body("t-6", "success", outputs=[])),
            ]
        )
        client = make_client(session)
        data = client.get_task("t-6", sleep=lambda _s: None)
        self.assertEqual(data["status"], "success")
        self.assertEqual(len(session.calls), 2)

    def test_get_task_404_is_not_retried(self):
        session = FakeSession([FakeResponse(404, {"code": 404, "message": "task not found"})])
        client = make_client(session)
        with self.assertRaises(HiAPIError) as raised:
            client.get_task("nope", sleep=lambda _s: None)
        self.assertEqual(len(session.calls), 1)
        self.assertIn("task not found", str(raised.exception))

    def test_upload_and_balance(self):
        session = FakeSession(
            [
                FakeResponse(200, {"url": "https://cdn.test/up.png", "expires_at": 123}),
                FakeResponse(200, {"code": 200, "data": {"remaining": 1.5}}),
            ]
        )
        client = make_client(session)
        url = client.upload_image("in.png", b"png-bytes", "image/png")
        self.assertEqual(url, "https://cdn.test/up.png")
        self.assertIn("files", session.calls[0])
        self.assertIn("file", session.calls[0]["files"])
        self.assertEqual(session.calls[0]["url"], "https://api.example.test/v1/uploads")
        self.assertEqual(client.balance()["remaining"], 1.5)


if __name__ == "__main__":
    unittest.main()
