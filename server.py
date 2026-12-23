"""Local POST /v1/spotlight, compatible with omp's Spotlight client."""

import gzip
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import zstandard

PORT = 8791
MAX_BODY = 32 * 1024 * 1024
FIELD_CHARS = 2000
IDLE_EXIT_SECONDS = 30 * 60
# omp stops waiting after 5 s, so a request still queued by then would be scored for nobody.
QUEUE_SECONDS = 3


def context_of(state, source):
    parts = [
        ("Task", state.get("task")),
        ("Earlier commands", "\n".join(state.get("commands") or [])[-FIELD_CHARS:]),
        ("Agent", state.get("said")),
        ("Command", source),
    ]
    return "\n".join(f"{name}: {text[:FIELD_CHARS]}" for name, text in parts if text)


def decode(body, encoding):
    if encoding == "zstd":
        with zstandard.ZstdDecompressor().stream_reader(body) as reader:
            body = reader.read(MAX_BODY + 1)
    elif encoding == "gzip":
        body = gzip.decompress(body)
    if len(body) > MAX_BODY:
        raise ValueError("body exceeds 32 MiB")
    request = json.loads(body)
    items, questions = request["items"], request["questions"]
    if not items or not all(isinstance(item, str) for item in items):
        raise ValueError("items must be a non-empty list of strings")
    if not 1 <= len(questions) <= 32:
        raise ValueError("expected 1-32 questions")
    state = request.get("state") or {}
    intent = state.get("intent") or state.get("task") or "the result"
    probes = {name: question["probe"].replace("{intent}", intent[:FIELD_CHARS]) for name, question in questions.items()}
    return items, probes, context_of(state, request.get("source"))


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def reply(self, status, payload, headers=None):
        data = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        for name, value in (headers or {}).items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(data)

    def busy(self):
        self.reply(503, {"error": self.server.progress}, {"Retry-After": "2"})

    def do_GET(self):
        if self.path != "/v1/spotlight":
            return self.reply(404, {"error": "not_found"})
        if self.server.scorer is None:
            return self.busy()
        self.send_response(204)
        self.end_headers()

    def do_POST(self):
        # The custom header keeps web pages from stopping the server with a cross-site request.
        if self.path == "/shutdown" and self.headers.get("X-Local-Spotlight"):
            self.reply(200, {})
            self.wfile.flush()
            os._exit(0)
        length = int(self.headers.get("Content-Length", 0))
        if self.path != "/v1/spotlight" or length > MAX_BODY:
            self.close_connection = True
            return self.reply(*((404, {"error": "not_found"}) if length <= MAX_BODY else (413, {"error": "payload_too_large"})))
        body = self.rfile.read(length)
        if self.server.scorer is None:
            return self.busy()
        try:
            items, probes, context = decode(body, self.headers.get("Content-Encoding"))
        except (ValueError, KeyError, TypeError, AttributeError, OSError, zstandard.ZstdError) as error:
            return self.reply(400, {"error": "bad_request", "message": str(error)})
        self.server.last_used = time.monotonic()
        if not self.server.gpu.acquire(timeout=QUEUE_SECONDS):
            print(f"busy: dropped {len(items)} items", flush=True)
            return self.reply(503, {"error": "busy"}, {"Retry-After": "2"})
        try:
            began = time.perf_counter()
            scores, tokens = self.server.scorer.score(items, list(probes.values()), context)
        finally:
            self.server.gpu.release()
        answers = {name: {"scores": values} for name, values in zip(probes, scores)}
        print(f"{len(items)} items, {len(probes)} questions, {tokens} tokens, {(time.perf_counter() - began) * 1000:.0f} ms", flush=True)
        self.reply(200, {"model": self.server.model, "answers": answers, "usage": {"input_tokens": tokens}})

    def log_message(self, *args):
        pass


class Server(ThreadingHTTPServer):
    # On Windows, address reuse would let two servers share the port.
    allow_reuse_address = os.name != "nt"
    daemon_threads = True
    scorer = None
    model = None
    progress = "loading"

    def report(self, text):
        self.progress = text

    def handle_error(self, request, client_address):
        if not isinstance(sys.exception(), ConnectionError):
            super().handle_error(request, client_address)


def main():
    try:
        server = Server(("127.0.0.1", PORT), Handler)
    except OSError:
        sys.exit(f"port {PORT} is taken: already running")
    server.gpu = threading.Lock()
    threading.Thread(target=server.serve_forever, daemon=True).start()
    # Imported only once the port is ours, so a duplicate launch exits before loading torch.
    from scorer import MODEL, Scorer

    scorer = Scorer(report=server.report)
    server.model = MODEL
    scorer.score(["warm", "up"], ["ready?"])
    server.last_used = time.monotonic()
    server.scorer = scorer
    print(f"ready on http://127.0.0.1:{PORT}/v1/spotlight", flush=True)
    while time.monotonic() - server.last_used < IDLE_EXIT_SECONDS:
        time.sleep(30)


if __name__ == "__main__":
    main()
