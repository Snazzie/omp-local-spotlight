"""Score a chat model on the held-out line-ranking samples, paired with the local server.

This sends the samples (Python standard library code and made-up logs) to OpenCode's cloud.

usage: eval_chat.py EFFORT COUNT    (OPENCODE_API_KEY set, server.py running)
"""

import json
import os
import pathlib
import random
import re
import statistics
import sys
import time
import urllib.error
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor

from calibrate import (
    CALIBRATION_FAILURES,
    CALIBRATION_MODULES,
    HELDOUT_FAILURES,
    HELDOUT_MODULES,
    auc,
    bm25,
    recall,
    samples,
)
from scorer import PROBE

MODEL = "subq-savant-1.4-free"
URL = "https://opencode.ai/inference/go/openai/v1/responses"
LOCAL = "http://127.0.0.1:8791/v1/spotlight"
ASK = """Below is numbered tool output. Find the lines needed for this goal: {question}

{lines}

Reply with only a JSON array of line ranges, most relevant first, covering at most {budget} lines in total, for example ["41-44", "12"]. Do not use tools."""


class Limited(Exception):
    pass


def post(url, payload, headers=()):
    request = urllib.request.Request(url, json.dumps(payload).encode(), {"Content-Type": "application/json", **dict(headers)})
    with urllib.request.urlopen(request, timeout=240) as response:
        return json.load(response)


def ask_chat(lines, question, effort):
    numbered = "\n".join(f"{i}: {line}" for i, line in enumerate(lines, 1))
    prompt = ASK.format(question=question, lines=numbered, budget=max(1, round(len(lines) * 0.25)))
    headers = {
        "Authorization": f"Bearer {os.environ['OPENCODE_API_KEY']}",
        "User-Agent": "qwen-spotlight-eval/1.0",
        "x-opencode-session": str(uuid.uuid4()),
    }
    began = time.perf_counter()
    try:
        reply = post(URL, {"model": MODEL, "input": prompt, "reasoning": {"effort": effort}}, headers)
    except urllib.error.HTTPError as error:
        message = error.read().decode(errors="replace")[:300]
        if error.code in (401, 402, 403, 429):
            raise Limited(f"HTTP {error.code}: {message}")
        return {"error": f"HTTP {error.code}: {message}"}
    except OSError as error:
        return {"error": repr(error)}
    text = "".join(c.get("text", "") for o in reply["output"] if o["type"] == "message" for c in o["content"])
    return {"text": text, "ms": (time.perf_counter() - began) * 1000, "usage": reply.get("usage")}


def ranked_lines(text, total):
    """Line indices in the order given, or None when the reply has no array."""
    found = re.search(r"\[[^\[\]]*\]", text)
    if not found:
        return None
    order = []
    for first, last in re.findall(r"(\d+)(?:\s*-\s*(\d+))?", found[0]):
        order += range(int(first) - 1, int(last or first))
    return list(dict.fromkeys(i for i in order if 0 <= i < total))


def main():
    effort, count = sys.argv[1], int(sys.argv[2])
    rng = random.Random(7)
    samples(CALIBRATION_MODULES, CALIBRATION_FAILURES, rng)
    by_group = {}
    for sample in samples(HELDOUT_MODULES, HELDOUT_FAILURES, rng):
        by_group.setdefault(sample[0], []).append(sample)
    chosen = [(f"{group}{i}", *rows[i]) for i in range(max(map(len, by_group.values()))) for group, rows in by_group.items() if i < len(rows)][:count]

    store = pathlib.Path(__file__).parent / "bench" / "results" / f"savant-{effort}.json"
    answers = json.loads(store.read_text()) if store.exists() else {}
    stopped = []

    def run(sample):
        name, _, lines, question, _ = sample
        if stopped or "text" in answers.get(name, {}):
            return
        try:
            answers[name] = ask_chat(lines, question, effort)
        except Limited as limit:
            stopped.append(str(limit))

    with ThreadPoolExecutor(3) as pool:
        list(pool.map(run, chosen))
    store.write_text(json.dumps(answers, indent=1))
    if stopped:
        print("stopped:", stopped[0])

    results, times, tokens, broken = {}, [], [], []
    for name, group, lines, question, gold in chosen:
        answer = answers.get(name)
        if answer is None:
            continue
        order = ranked_lines(answer["text"], len(lines)) if "text" in answer else None
        if order is None:
            broken.append((name, answer.get("error") or answer["text"][:120]))
            order = []
        if "ms" in answer:
            times.append(answer["ms"])
            tokens.append(answer["usage"]["output_tokens"])
        savant = [0.0] * len(lines)
        for rank, i in enumerate(order):
            savant[i] = 1 - rank / len(lines)
        budget = max(1, round(len(lines) * 0.25))
        local = post(LOCAL, {"items": lines, "questions": {"q": {"probe": PROBE.replace("{intent}", question)}}})["answers"]["q"]["scores"]
        for model, scores in (("savant", savant), ("qwen1.7b", local), ("bm25", bm25(lines, question))):
            kept = len(gold & set(order[:budget])) / len(gold) if model == "savant" else recall(scores, gold)
            top = scores.index(max(scores)) in gold and max(scores) > 0
            results.setdefault((group, model), []).append((kept, top, auc(scores, gold), min(len(order), budget) / len(lines)))
    for (group, model), rows in sorted(results.items()):
        kept, top, area, size = map(statistics.mean, zip(*rows))
        extra = f"  lines returned {size:.1%}" if model == "savant" else ""
        print(f"{group:5} {model:9} n={len(rows):3} recall@25% {kept:.3f}  top-1 right {top:.3f}  AUC {area:.3f}{extra}")
    if times:
        times.sort()
        print(f"savant {effort}: median {statistics.median(times) / 1000:.1f} s, p90 {times[int(len(times) * 0.9)] / 1000:.1f} s, max {times[-1] / 1000:.1f} s; median output tokens {statistics.median(tokens):.0f}")
    print(f"unusable replies: {len(broken)}", broken[:3])


if __name__ == "__main__":
    main()
