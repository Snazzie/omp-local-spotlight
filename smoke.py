"""Run against a started server.py."""

import gzip
import json
import random
import threading
import time
import urllib.error
import urllib.request

import zstandard

from calibrate import HELDOUT_FAILURES, log_samples

URL = "http://127.0.0.1:8791/v1/spotlight"


def post(body, encoding=None):
    headers = {"Content-Type": "application/json", **({"Content-Encoding": encoding} if encoding else {})}
    try:
        with urllib.request.urlopen(urllib.request.Request(URL, body, headers), timeout=120) as response:
            return response.status, json.load(response)
    except urllib.error.HTTPError as error:
        return error.code, json.load(error)


def body_of(items, probes):
    return json.dumps(
        {"model": "x", "state": {"task": "fix it"}, "source": "make", "items": items, "questions": {k: {"probe": v} for k, v in probes.items()}}
    ).encode()


assert urllib.request.urlopen(URL).status == 204
_, lines, question, gold = next(iter(log_samples(HELDOUT_FAILURES[1:], 1, random.Random(3))))
plain = body_of(lines, {"why": f"To get {question}, the key line is: `", "slow": "To get slow requests, the key line is: `"})
status, answer = post(plain)
assert status == 200 and set(answer["answers"]) == {"why", "slow"}
scores = answer["answers"]["why"]["scores"]
assert len(scores) == len(lines) and max(range(len(lines)), key=scores.__getitem__) in gold
for encoding, pack in (("gzip", gzip.compress), ("zstd", zstandard.compress)):
    status, packed = post(pack(plain), encoding)
    assert status == 200 and len(packed["answers"]["why"]["scores"]) == len(lines), encoding

rng = random.Random(5)
long = [f"{i} GET /api/item/{rng.randint(1, 10**6)} 200 {rng.randint(1, 90)}ms" for i in range(700)]
long[490] = "FATAL: could not open /etc/app/key.pem: Permission denied"
began = time.perf_counter()
status, answer = post(body_of(long, {"why": "To get why the service died, the key line is: `"}))
seconds = time.perf_counter() - began
assert status == 200, answer
scores = answer["answers"]["why"]["scores"]
rank = sorted(range(len(long)), key=lambda i: -scores[i]).index(490) + 1
print(f"long input: {answer['usage']['input_tokens']} tokens, {seconds:.2f} s, planted line ranked {rank}/{len(long)}")

huge, given_up = body_of(long * 20, {"why": "To get why the service died, the key line is: `"}), []
began = time.perf_counter()
worker = threading.Thread(target=lambda: given_up.append((post(huge), time.perf_counter() - began)))
worker.start()
time.sleep(0.2)
status, _ = post(plain)
seconds = time.perf_counter() - began
worker.join()
((refused, reason), gave_up_after), = given_up
print(f"huge input: {refused} {reason} after {gave_up_after:.2f} s; request behind it: {status} after {seconds:.2f} s")
assert (refused, reason, status) == (503, {"error": "too_slow"}, 200)

for bad in (b"{", b"[]", body_of([], {"q": "?"}), body_of(["a"], {})):
    assert post(bad)[0] == 400, bad
assert post(b"not zstd", "zstd")[0] == 400
assert post(plain)[0] == 200
print("ok")
