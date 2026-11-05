"""Tests for dashboard.py. No API keys, GPU or real main.py needed: a tiny fake
main.py stands in for the pipeline.   Run:  python -m unittest test_dashboard -v
"""
import json
import tempfile
import textwrap
import threading
import time
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import dashboard

FAKE_OK = textwrap.dedent('''
    import sys
    print("ARGS=" + " ".join(sys.argv[1:]))
    print("Retrieval round 1: selected 1 top paragraphs across 1 papers (k=1)")
    print("#1  paper=2003.03131  para_id=70215  section='Results'  score=0.9935 (dense=0.730, bm25=21.14)")
    print("    The seed lexicon is the one million most frequent substrings.")
    print("Classifier state: SUFFICIENT")
    print("Answer:")
    print("A set of frequent substrings.")
''')
FAKE_FAIL = 'import sys; print("Traceback: boom"); sys.exit(3)'
FAKE_SLOW = 'import time; print("started", flush=True); time.sleep(30)'


def post(base, body, raw=False):
    data = body if raw else json.dumps(body).encode()
    req = urllib.request.Request(base + "/run", data=data, method="POST",
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            return r.status, r.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()


class DashboardTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self._orig = (dashboard.ROOT, dashboard.MAIN)
        dashboard.ROOT = self.root
        self.use_fake(FAKE_OK)
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), dashboard.Handler)
        self.base = "http://127.0.0.1:%d" % self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def tearDown(self):
        proc = dashboard._current
        if proc is not None and proc.poll() is None:
            proc.kill()
        self.server.shutdown()
        self.server.server_close()
        dashboard.ROOT, dashboard.MAIN = self._orig
        self.tmp.cleanup()

    def use_fake(self, code):
        dashboard.MAIN = self.root / "main.py"
        dashboard.MAIN.write_text(code)

    def test_page_served(self):
        with urllib.request.urlopen(self.base + "/") as r:
            html = r.read().decode()
        self.assertIn("Sufficiency-Aware QASPER RAG", html)
        self.assertIn("Retrieved evidence", html)

    def test_health_and_404(self):
        with urllib.request.urlopen(self.base + "/health") as r:
            self.assertTrue(json.loads(r.read())["main_found"])
        with self.assertRaises(urllib.error.HTTPError) as c:
            urllib.request.urlopen(self.base + "/nope")
        self.assertEqual(c.exception.code, 404)

    def test_command_uses_split_and_query(self):
        cmd = dashboard.build_command("What is X?")
        self.assertEqual(cmd[-4:], ["--split", "test", "--query", "What is X?"])
        self.assertEqual(cmd[1], "-u")  # unbuffered, so output streams live

    def test_streams_pipeline_output_and_exit_line(self):
        status, body = post(self.base, {"query": "What is the seed lexicon?"})
        self.assertEqual(status, 200)
        self.assertIn("ARGS=--split test --query What is the seed lexicon?", body)
        self.assertIn("Classifier state: SUFFICIENT", body)
        self.assertIn("[process exited with code 0 after", body)

    def test_nonzero_exit_code_reported(self):
        self.use_fake(FAKE_FAIL)
        _, body = post(self.base, {"query": "x"})
        self.assertIn("Traceback: boom", body)
        self.assertIn("[process exited with code 3", body)

    def test_input_validation(self):
        self.assertEqual(post(self.base, {"query": "   "})[0], 400)
        self.assertEqual(post(self.base, {})[0], 400)
        self.assertEqual(post(self.base, b"not json", raw=True)[0], 400)
        self.assertEqual(post(self.base, {"query": "a" * (dashboard.MAX_QUERY_CHARS + 1)})[0], 400)

    def test_missing_main_returns_500(self):
        dashboard.MAIN.unlink()
        status, body = post(self.base, {"query": "x"})
        self.assertEqual(status, 500)
        self.assertIn("main.py not found", body)

    def test_query_with_shell_characters_is_passed_literally(self):
        _, body = post(self.base, {"query": 'a"; echo HACKED; "'})
        self.assertIn('--query a"; echo HACKED; "', body)  # echoed as an argument, never executed
        self.assertNotIn("\nHACKED", body)

    def test_new_run_stops_the_previous_one(self):
        self.use_fake(FAKE_SLOW)
        first = dashboard.start_pipeline("one")
        time.sleep(0.3)
        second = dashboard.start_pipeline("two")
        first.wait(timeout=5)
        self.assertIsNotNone(first.poll())   # old process was killed
        self.assertIsNone(second.poll())     # new one is still running


if __name__ == "__main__":
    unittest.main()
