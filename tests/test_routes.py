"""Who may write the server's API key: loopback only, unless the operator opts in."""

from __future__ import annotations

import unittest

from py import hiapi_routes as routes


class RemoteConfigTests(unittest.TestCase):
    def test_loopback_addresses_may_write(self):
        for remote in ("127.0.0.1", "127.0.0.2", "::1", "::ffff:127.0.0.1", "::1%lo0"):
            self.assertTrue(routes.may_write_config(remote, {}), remote)

    def test_other_machines_may_not_write_by_default(self):
        for remote in ("192.168.1.20", "10.0.0.5", "203.0.113.9", "fe80::1", "::ffff:10.0.0.5", "unknown", None):
            self.assertFalse(routes.may_write_config(remote, {}), remote)

    def test_the_operator_can_opt_in(self):
        self.assertTrue(routes.may_write_config("203.0.113.9", {routes.ENV_ALLOW_REMOTE: "1"}))
        self.assertTrue(routes.may_write_config("203.0.113.9", {routes.ENV_ALLOW_REMOTE: "true"}))
        self.assertFalse(routes.may_write_config("203.0.113.9", {routes.ENV_ALLOW_REMOTE: "0"}))
        self.assertFalse(routes.may_write_config("203.0.113.9", {routes.ENV_ALLOW_REMOTE: ""}))

    def test_the_refusal_points_at_the_environment_variable(self):
        message = routes.REMOTE_CONFIG_REFUSED
        self.assertIn("HIAPI_API_KEY", message)
        self.assertIn("HIAPI_ALLOW_REMOTE_CONFIG=1", message)


if __name__ == "__main__":
    unittest.main()
