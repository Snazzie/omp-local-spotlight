"""Local POST /v1/spotlight, compatible with omp's Spotlight client."""

import argparse
import gzip
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import zstandard

import cloud
from preferred import FORWARDED, Preferred

PORT = 8791
# Cloud models get their own port, so a session set to rank locally can never reach one.
CLOUD_PORT = 8792
CLOUD_REQUESTS = 8
MAX_BODY = 32 * 1024 * 1024
FIELD_CHARS = 2000
IDLE_EXIT_SECONDS = 30 * 60
# omp stops waiting after 5 s, so an answer later than that is for nobody and only holds up other sessions.
ANSWER_SECONDS = 5
# Most rankings take under a second, so one that starts by now can still arrive in time.
QUEUE_SECONDS = 4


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
        self.reply(503, {"error": self.server.progress}, {"Retry-After": "2", "X-Model": self.server.choice})

    def preferred(self):
        """None for a forwarded request, so two servers never pass one back and forth."""
        return None if self.headers.get(FORWARDED) else self.server.preferred

    def may_control(self):
        # The custom header and Host check keep web pages from controlling the server.
        host = self.headers.get("Host", "").split(":")[0]
        return self.client_address[0] == "127.0.0.1" and host in ("127.0.0.1", "localhost") and self.headers.get("X-Local-Spotlight")

    def do_GET(self):
        if self.path != "/v1/spotlight":
            return self.reply(404, {"error": "not_found"})
        preferred = self.preferred()
        if preferred and preferred.up():
            self.send_response(204)
            self.send_header("X-Model", self.server.choice)
            self.send_header("X-Served-By", preferred.host)
            return self.end_headers()
        self.server.need_model.set()
        if self.server.scorer is None:
            return self.busy()
        self.send_response(204)
        self.send_header("X-Model", self.server.choice)
        self.end_headers()

    def do_POST(self):
        arrived = time.monotonic()
        if self.path == "/shutdown" and self.may_control() and not self.server.shared:
            self.reply(200, {})
            self.wfile.flush()
            os._exit(0)
        length = int(self.headers.get("Content-Length", 0))
        if self.path == "/prefer" and self.may_control() and length <= FIELD_CHARS:
            try:
                self.server.prefer(json.loads(self.rfile.read(length)))
            except ValueError as error:
                return self.reply(400, {"error": "bad_request", "message": str(error)})
            return self.reply(200, {})
        if self.path != "/v1/spotlight" or length > MAX_BODY:
            self.close_connection = True
            return self.reply(*((404, {"error": "not_found"}) if length <= MAX_BODY else (413, {"error": "payload_too_large"})))
        body = self.rfile.read(length)
        if self.server.cloud and self.headers.get("Origin"):
            # A web page could otherwise spend the provider allowance.
            return self.reply(403, {"error": "forbidden"})
        try:
            items, probes, context = decode(body, self.headers.get("Content-Encoding"))
        except (ValueError, KeyError, TypeError, AttributeError, OSError, zstandard.ZstdError) as error:
            return self.reply(400, {"error": "bad_request", "message": str(error)})
        self.server.last_used = time.monotonic()
        preferred = self.preferred()
        if preferred:
            began = time.perf_counter()
            try:
                answer = preferred.rank(body, self.headers.get("Content-Encoding"))
            except TimeoutError:
                return self.reply(503, {"error": "busy"})
            if answer is not None:
                print(f"{len(items)} items, {len(probes)} questions, forwarded, {(time.perf_counter() - began) * 1000:.0f} ms", flush=True)
                return self.reply(200, answer)
        if self.server.scorer is None:
            self.server.need_model.set()
            return self.busy()
        if not self.server.slots.acquire(timeout=max(0, arrived + QUEUE_SECONDS - time.monotonic())):
            print(f"busy: dropped {len(items)} items", flush=True)
            return self.reply(503, {"error": "busy"}, {"Retry-After": "2"})
        try:
            began = time.perf_counter()
            scores, tokens = self.server.scorer.score(items, list(probes.values()), context, arrived + ANSWER_SECONDS)
        except TimeoutError as error:
            print(f"too slow: dropped {len(items)} items, {error}, {(time.perf_counter() - began) * 1000:.0f} ms", flush=True)
            return self.reply(503, {"error": "too_slow"})
        except cloud.CloudError as error:
            print(f"failed: dropped {len(items)} items, {error}", flush=True)
            self.reply(503, {"error": "cloud_failed"})
            if error.bad_key:
                # The next omp turn starts a server with the current key.
                self.wfile.flush()
                os._exit(1)
            return None
        finally:
            self.server.slots.release()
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
    choice = None
    progress = "loading"
    preferred = None
    cloud = False
    shared = False
    last_used = 0

    def report(self, text):
        self.progress = text

    def prefer(self, text):
        if text != (self.preferred and self.preferred.text):
            self.preferred = Preferred(text, PORT) if text else None

    def idle(self):
        return not self.shared and time.monotonic() - self.last_used > IDLE_EXIT_SECONDS

    def handle_error(self, request, client_address):
        if not isinstance(sys.exception(), ConnectionError):
            super().handle_error(request, client_address)


def serve_cloud(model, url):
    """model is PROVIDER/ID, url is the full System One endpoint."""
    key = os.environ.get("RANKING_API_KEY")
    if not key:
        sys.exit(f"{model} needs its provider's key in RANKING_API_KEY")
    try:
        server = Server(("127.0.0.1", CLOUD_PORT), Handler)
    except OSError:
        sys.exit(f"port {CLOUD_PORT} is taken: already running")
    server.cloud = True
    server.choice = server.model = model
    server.slots = threading.BoundedSemaphore(CLOUD_REQUESTS)
    server.need_model = threading.Event()
    server.last_used = time.monotonic()
    threading.Thread(target=server.serve_forever, daemon=True).start()
    scorer = cloud.Scorer(url, model.split("/", 1)[1], key)
    try:
        scorer.score(["warm", "up"], ["ready?"], "", time.monotonic() + 30)
    except (cloud.CloudError, TimeoutError) as error:
        sys.exit(f"{model} is not usable: {error}")
    server.scorer = scorer
    print(f"ready on http://127.0.0.1:{CLOUD_PORT}/v1/spotlight", flush=True)
    while not server.idle():
        time.sleep(30)


def main(model, host="127.0.0.1", prefer=None, cloud_url=None):
    if cloud_url:
        if host != "127.0.0.1" or prefer:
            sys.exit(f"{model} runs in the cloud, so --host and --prefer do not apply")
        if "/" not in model:
            sys.exit(f"a cloud model is named PROVIDER/ID, not {model}")
        return serve_cloud(model, cloud_url)
    try:
        server = Server((host, PORT), Handler)
    except OSError:
        sys.exit(f"port {PORT} is taken: already running")
    server.choice = model
    server.slots = threading.BoundedSemaphore(1)
    server.need_model = threading.Event()
    server.shared = host != "127.0.0.1"
    server.last_used = time.monotonic()
    server.prefer(prefer)
    if not prefer:
        server.need_model.set()
    threading.Thread(target=server.serve_forever, daemon=True).start()
    from model import MODELS, fetch

    chosen = MODELS[model]
    folder = fetch(chosen.name, chosen.revision, server.report)
    # The preferred machine may do all the work, so GPU memory is taken only when this one has to.
    while not server.need_model.wait(30):
        if server.idle():
            return
    # Imported only once the port is ours, so a duplicate launch exits before loading torch.
    from scorer import Scorer

    scorer = Scorer(folder, chosen.heads)
    server.model = chosen.name
    scorer.score(["warm", "up"], ["ready?"])
    server.last_used = time.monotonic()
    server.scorer = scorer
    print(f"ready on http://127.0.0.1:{PORT}/v1/spotlight", flush=True)
    while not server.idle():
        time.sleep(30)


if __name__ == "__main__":
    from model import DEFAULT, MODELS

    options = argparse.ArgumentParser()
    options.add_argument("--model", default=DEFAULT, help=f"{' or '.join(MODELS)}, or PROVIDER/ID with --cloud-url")
    options.add_argument("--cloud-url", help="System One endpoint of a cloud model, which receives the tool output")
    options.add_argument("--host", default="127.0.0.1", help="0.0.0.0 serves other machines and never exits when idle")
    options.add_argument("--prefer", help="address of a server to use while it answers")
    chosen = options.parse_args()
    if not chosen.cloud_url and chosen.model not in MODELS:
        options.error(f"{chosen.model} is not a local model ({', '.join(MODELS)})")
    main(**vars(chosen))
