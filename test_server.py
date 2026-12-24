"""Server behaviour with a stand-in model: no GPU or download needed. Run: uv run test_server.py"""

import json
import os
import sys
import threading
import time
import types
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cloud
import preferred
import server

server.PORT = 8795
server.CLOUD_PORT = 8796
CLOUD_URL = f"http://127.0.0.1:{server.CLOUD_PORT}/v1/spotlight"
URL = f"http://127.0.0.1:{server.PORT}/v1/spotlight"
load = threading.Event()
reported = threading.Event()


class StubScorer:
    def __init__(self, folder, heads_file):
        assert (folder, heads_file) == ("folder of stub", "stub heads")

    def score(self, items, probes, context="", deadline=None):
        if items[0] == "slow":
            time.sleep(server.QUEUE_SECONDS + 1.5)
        if items[0] == "huge" and time.monotonic() + 60 > deadline:
            raise TimeoutError("read 0")
        return [[1.0] * len(items) for _ in probes], len(items)


def stub_fetch(name, revision, report):
    report("downloading model 42%")
    reported.set()
    load.wait()
    return f"folder of {name}"


sys.modules["scorer"] = types.SimpleNamespace(Scorer=StubScorer)
sys.modules["model"] = types.SimpleNamespace(MODELS={"small": types.SimpleNamespace(name="stub", revision="1", heads="stub heads")}, fetch=stub_fetch)


class OtherMachine(BaseHTTPRequestHandler):
    received = []

    def do_GET(self):
        self.send_response(204)
        self.end_headers()

    def do_POST(self):
        self.received.append(dict(self.headers))
        if b"slow" in self.rfile.read(int(self.headers["Content-Length"])):
            time.sleep(preferred.ANSWER_SECONDS + 0.5)
        body = b'{"model": "other", "answers": {"q": {"scores": [0.5]}}}'
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


class OpenCode(BaseHTTPRequestHandler):
    """Stands in for the System One endpoint: a line's score is the number written in it."""

    received = []

    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.received.append((self.headers["Authorization"], request))
        lines = request["state"].split("Tool output:\n")[1].split("\n")
        status, reply = 200, {}
        if lines[0] == "1: fail":
            status = 500
        elif lines[0] == "1: slow":
            time.sleep(server.ANSWER_SECONDS + 1)
        if status == 200:
            answers = {f"l{line.split(': ')[0]}": {"noul": float(line.split(": ")[1]) if line[-1].isdigit() else 0.0} for line in lines}
            reply = {"answers": answers, "usage": {"input_tokens": len(lines)}}
        body = json.dumps(reply).encode()
        self.send_response(status)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


def ask_cloud(items, probes=("To get a, the key line is:",), headers={}):
    body = json.dumps({"items": items, "questions": {f"q{i}": {"probe": probe} for i, probe in enumerate(probes)}}).encode()
    try:
        with urllib.request.urlopen(urllib.request.Request(CLOUD_URL, body, headers), timeout=20) as response:
            return response.status, json.load(response)
    except urllib.error.HTTPError as error:
        return error.code, json.load(error)


def prefer(address, headers={"X-Local-Spotlight": "1"}):
    url = f"http://127.0.0.1:{server.PORT}/prefer"
    try:
        with urllib.request.urlopen(urllib.request.Request(url, json.dumps(address).encode(), headers)) as response:
            return response.status
    except urllib.error.HTTPError as error:
        return error.code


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
        threading.Thread(target=server.main, args=("small",), daemon=True).start()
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

    def test_says_which_model_was_chosen(self):
        with urllib.request.urlopen(URL) as response:
            self.assertEqual(response.headers["X-Model"], "small")

    def test_rejects_malformed_request(self):
        self.assertEqual(send(b"not json")[0], 400)

    def test_second_server_refuses_to_start(self):
        with self.assertRaises(SystemExit):
            server.main("small")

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

    def test_gives_up_on_request_too_long_to_answer_then_recovers(self):
        status, body = ask("huge")
        self.assertEqual((status, json.loads(body)), (503, {"error": "too_slow"}))
        self.assertEqual(ask("after")[0], 200)

    def test_uses_preferred_machine_and_falls_back_when_it_stops(self):
        other = ThreadingHTTPServer(("127.0.0.1", 0), OtherMachine)
        threading.Thread(target=other.serve_forever, daemon=True).start()
        self.addCleanup(prefer, None)
        self.assertEqual(prefer(f"127.0.0.1:{other.server_port}"), 200)
        body = json.dumps({"items": ["a"], "questions": {"q": {"probe": "x"}}}).encode()
        with urllib.request.urlopen(urllib.request.Request(URL, body, {"Authorization": "Bearer secret"})) as response:
            self.assertEqual(json.load(response)["model"], "other")
        self.assertNotIn("authorization", {name.lower() for name in OtherMachine.received[-1]})
        other.shutdown()
        other.server_close()
        self.assertEqual(json.loads(ask("a")[1])["model"], "stub")

    def test_one_slow_answer_keeps_the_preferred_machine_and_two_drop_it(self):
        other = ThreadingHTTPServer(("127.0.0.1", 0), OtherMachine)
        other.handle_error = lambda *args: None
        threading.Thread(target=other.serve_forever, daemon=True).start()
        self.addCleanup(other.shutdown)
        self.addCleanup(prefer, None)
        prefer(f"127.0.0.1:{other.server_port}")
        self.assertEqual(ask("slowly")[0], 503)
        self.assertEqual(json.loads(ask("a")[1])["model"], "other")
        self.assertEqual(ask("slowly")[0], 503)
        self.assertEqual(json.loads(ask("slowly")[1])["model"], "stub")

    def test_unreachable_preferred_machine_falls_back_in_time(self):
        self.addCleanup(prefer, None)
        prefer("192.0.2.1")
        began = time.monotonic()
        self.assertEqual(json.loads(ask("a")[1])["model"], "stub")
        self.assertLess(time.monotonic() - began, 3)

    def test_server_preferring_itself_still_answers(self):
        self.addCleanup(prefer, None)
        prefer(f"127.0.0.1:{server.PORT}")
        self.assertEqual(json.loads(ask("a")[1])["model"], "stub")

    def test_rejects_bad_address_and_web_pages(self):
        self.assertEqual(prefer("ftp://box"), 400)
        self.assertEqual(prefer("box", {}), 404)


class CloudTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        opencode = ThreadingHTTPServer(("127.0.0.1", 0), OpenCode)
        opencode.handle_error = lambda *args: None
        threading.Thread(target=opencode.serve_forever, daemon=True).start()
        cls.url = f"http://127.0.0.1:{opencode.server_port}/v1/systemone"
        os.environ["RANKING_API_KEY"] = "go-key"
        threading.Thread(target=server.main, args=("some/new/model:free",), kwargs={"cloud_url": cls.url}, daemon=True).start()
        for _ in range(100):
            try:
                with urllib.request.urlopen(CLOUD_URL) as response:
                    cls.model = response.headers["X-Model"]
                    return
            except urllib.error.URLError:
                time.sleep(0.1)
        raise AssertionError("cloud server did not become ready")

    def test_keeps_line_order_across_requests_and_questions(self):
        items = [str(i) for i in range(cloud.LINES_PER_REQUEST * 2 + 5)]
        status, reply = ask_cloud(items, ("To get a, the key line is:", "To get b, the key line is:"))
        expected = {"scores": [float(item) for item in items]}
        self.assertEqual((status, reply["model"], reply["answers"]), (200, "some/new/model:free", {"q0": expected, "q1": expected}))
        self.assertEqual(self.model, "some/new/model:free")
        key, request = OpenCode.received[-1]
        self.assertEqual((key, request["model"]), ("Bearer go-key", "new/model:free"))

    def test_reports_failure_then_recovers(self):
        self.assertEqual(ask_cloud(["fail"]), (503, {"error": "cloud_failed"}))
        self.assertEqual(ask_cloud(["1"])[0], 200)

    def test_gives_up_on_slow_answer(self):
        began = time.monotonic()
        self.assertEqual(ask_cloud(["slow"]), (503, {"error": "too_slow"}))
        self.assertLess(time.monotonic() - began, server.ANSWER_SECONDS + 0.8)

    def test_rejects_web_pages(self):
        self.assertEqual(ask_cloud(["1"], headers={"Origin": "https://example.com"})[0], 403)

    def test_refuses_to_serve_other_machines_or_start_without_key(self):
        with self.assertRaises(SystemExit):
            server.main("some/model", host="0.0.0.0", cloud_url=self.url)
        key = os.environ.pop("RANKING_API_KEY")
        self.addCleanup(os.environ.__setitem__, "RANKING_API_KEY", key)
        with self.assertRaises(SystemExit):
            server.main("some/model", cloud_url=self.url)


if __name__ == "__main__":
    unittest.main()
