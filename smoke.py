"""Run against a started server.py."""

import gzip
import json
import random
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
long = [f"{i} GET /api/item/{rng.randint(1, 10**6)} 200 {rng.randint(1, 90)}ms" for i in range(3000)]
long[2100] = "FATAL: could not open /etc/app/key.pem: Permission denied"
began = time.perf_counter()
status, answer = post(body_of(long, {"why": "To get why the service died, the key line is: `"}))
seconds = time.perf_counter() - began
scores = answer["answers"]["why"]["scores"]
rank = sorted(range(len(long)), key=lambda i: -scores[i]).index(2100) + 1
print(f"long input: {answer['usage']['input_tokens']} tokens, {seconds:.2f} s, planted line ranked {rank}/{len(long)}")

for bad in (b"{", b"[]", body_of([], {"q": "?"}), body_of(["a"], {})):
    assert post(bad)[0] == 400, bad
assert post(b"not zstd", "zstd")[0] == 400
assert post(plain)[0] == 200
print("ok")
