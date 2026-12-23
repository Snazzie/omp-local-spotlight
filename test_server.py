"""Server behaviour with a stand-in model: no GPU or download needed. Run: uv run test_server.py"""

import json
import sys
import threading
import time
import types
import unittest
import urllib.error
import urllib.request

import server

server.PORT = 8795
URL = f"http://127.0.0.1:{server.PORT}/v1/spotlight"
load = threading.Event()
reported = threading.Event()


class StubScorer:
    def __init__(self, report):
        report("downloading model 42%")
        reported.set()
        load.wait()

    def score(self, items, probes, context=""):
        if items[0] == "slow":
            time.sleep(server.QUEUE_SECONDS + 1.5)
        return [[1.0] * len(items) for _ in probes], len(items)


sys.modules["scorer"] = types.SimpleNamespace(MODEL="stub", Scorer=StubScorer)


def send(body=None):
    try:
        with urllib.request.urlopen(urllib.request.Request(URL, body), timeout=20) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as error:
        return error.code, error.read()


def ask(item):
    return send(json.dumps({"items": [item], "questions": {"q": {"probe": "x"}}}).encode())


class ServerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        threading.Thread(target=server.main, daemon=True).start()
        reported.wait()
        for _ in range(50):
            try:
                cls.while_loading = send(), ask("early")
                break
            except urllib.error.URLError:
                time.sleep(0.1)
        load.set()
        while send()[0] != 204:
            time.sleep(0.1)

    def test_reports_download_progress_until_ready(self):
        for status, body in self.while_loading:
            self.assertEqual((status, json.loads(body)), (503, {"error": "downloading model 42%"}))

    def test_scores_every_item(self):
        status, body = ask("a line")
        self.assertEqual((status, json.loads(body)["answers"]), (200, {"q": {"scores": [1.0]}}))

    def test_rejects_malformed_request(self):
        self.assertEqual(send(b"not json")[0], 400)

    def test_second_server_refuses_to_start(self):
        with self.assertRaises(SystemExit):
            server.main()

    def test_drops_request_queued_past_the_limit_then_recovers(self):
        slow = []
        worker = threading.Thread(target=lambda: slow.append(ask("slow")[0]))
        worker.start()
        time.sleep(0.3)
        status, body = ask("queued")
        self.assertEqual((status, json.loads(body)), (503, {"error": "busy"}))
        worker.join()
        self.assertEqual(slow, [200])
        self.assertEqual(ask("after")[0], 200)


if __name__ == "__main__":
    unittest.main()
