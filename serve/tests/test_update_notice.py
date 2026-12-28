"""--update-notice: what it asks, when it speaks and when it stays silent."""
import http.server
import tempfile
import threading
import time
import unittest
from pathlib import Path

from serve import update_notice as U


class FakeGitHub:
    """A server on this computer that answers as the "latest release" page does."""

    def __init__(self, status=302, where="", wait=0.0):
        seen = self.seen = []

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_HEAD(self):
                seen.append((self.command, self.path, dict(self.headers)))
                time.sleep(wait)
                self.send_response(status)
                if where:
                    self.send_header("Location", where)
                self.end_headers()

            def log_message(self, *args):
                pass
        self.server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}/latest"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.server.shutdown()
        self.server.server_close()


TAG = "https://github.com/antoinewakim/Basalt-4090/releases/tag/"


class UpdateNotice(unittest.TestCase):
    def test_only_a_newer_release_is_named(self):
        self.assertIn("4090.7 (you have 4090.6)", U.message("v0.11.0-4090.6", "v0.11.0-4090.7"))
        self.assertIn("4090.10 (you have 4090.9)", U.message("v0.11.0-4090.9", "v0.11.0-4090.10"))
        self.assertIn("v0.12.0-4090.1 (you have v0.11.0-4090.9)", U.message("v0.11.0-4090.9", "v0.12.0-4090.1"))
        for have, newest in (("v0.11.0-4090.6", "v0.11.0-4090.6"), ("v0.11.0-4090.6", "v0.11.0-4090.5"), ("v0.12.0-4090.1", "v0.11.0-4090.9"),
                             ("v0.11.0-4090.6", ""), ("", "v0.11.0-4090.7"), ("v0.11.0-4090.6", "releases"), ("v0.11.0-4090.6", "v0.11.0")):
            self.assertEqual(U.message(have, newest), "", (have, newest))

    def test_the_tag_comes_from_where_the_page_leads(self):
        with FakeGitHub(where=TAG + "v0.11.0-4090.7") as hub:
            self.assertEqual(U.latest(hub.url), "v0.11.0-4090.7")
        (method, path, headers), = hub.seen             # one request, not followed
        self.assertEqual((method, path, headers["User-Agent"]), ("HEAD", "/latest", "Basalt-4090"))
        self.assertLessEqual({h.lower() for h in headers}, {"host", "user-agent", "connection", "accept-encoding"})

    def test_no_answer_is_silent(self):
        with FakeGitHub(status=200) as hub:
            self.assertEqual(U.latest(hub.url), "")
        self.assertEqual(U.latest(hub.url, timeout=2), "")                      # nobody there any more
        with FakeGitHub(status=503) as hub:
            self.assertEqual(U.latest(hub.url), "")
        with FakeGitHub(where=TAG + "v0.11.0-4090.7", wait=1.5) as hub:
            self.assertEqual(U.latest(hub.url, timeout=0.3), "")
        self.assertEqual(U.latest("http://no-such-host.invalid/latest", timeout=2), "")

    def test_it_waits_for_the_model_and_holds_nothing_up(self):
        said, ready = [], threading.Event()
        t0 = time.monotonic()
        thread = U.start(ready, "v0.11.0-4090.6", ask=lambda: time.sleep(0.2) or "v0.11.0-4090.7", say=said.append)
        self.assertLess(time.monotonic() - t0, 0.15)
        self.assertTrue(thread.daemon)
        time.sleep(0.4)
        self.assertEqual(said, [])
        ready.set()
        thread.join(5)
        self.assertEqual(len(said), 1)
        self.assertIn("[server] update", said[0])
        self.assertIn(U.LATEST, said[0])

    def test_a_program_built_from_the_source_does_not_ask(self):
        def never():
            raise AssertionError("asked")
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(U.installed(Path(d)), "")
            self.assertIsNone(U.start(threading.Event(), U.installed(Path(d)), ask=never))
            (Path(d) / "RELEASE").write_text("v0.11.0-4090.6\n", encoding="utf-8")
            self.assertEqual(U.installed(Path(d)), "v0.11.0-4090.6")


if __name__ == "__main__":
    unittest.main()
