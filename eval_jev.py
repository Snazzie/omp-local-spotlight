"""Score Jev, or another System One model OpenCode offers, on the held-out line-ranking samples.

Asks about every line of a sample in one request. This sends the samples (Python standard library
code and made-up logs) to OpenCode's cloud.

usage: eval_jev.py MODEL    (OPENCODE_API_KEY set, unless every answer is already saved)
"""

import json
import os
import pathlib
import random
import statistics
import sys
import time
import urllib.error
import urllib.request

import cloud
from calibrate import CALIBRATION_FAILURES, CALIBRATION_MODULES, HELDOUT_FAILURES, HELDOUT_MODULES, auc, recall, samples, saved_at_90, text_needed


LISTINGS = {"OpenCode Go": "https://opencode.ai/inference/go/v1/models", "OpenCode": "https://opencode.ai/inference/v1/models"}


def find(model):
    """The service offering the model, Go first, and its System One endpoint."""
    offered = set()
    for service, listing in LISTINGS.items():
        request = urllib.request.Request(listing, headers={"User-Agent": "omp-local-spotlight-ranking"})
        with urllib.request.urlopen(request, timeout=30) as response:
            endpoints = {entry["id"]: entry["api"]["systemone"]["base_url"] for entry in json.load(response)["data"] if "systemone" in (entry.get("api") or {})}
        if model in endpoints:
            return service, f"{endpoints[model]}/systemone"
        offered |= endpoints.keys()
    raise SystemExit(f"OpenCode does not offer {model}. System One models: {', '.join(sorted(offered))}")


def ask(url, model, lines, question):
    began = time.perf_counter()
    try:
        scores, tokens = cloud.ask(url, model, lines, question, os.environ["OPENCODE_API_KEY"], 60)
        return {
            "scores": scores,
            "ms": round((time.perf_counter() - began) * 1000),
            "tokens": tokens,
        }
    except urllib.error.HTTPError as error:
        raise SystemExit(f"HTTP {error.code}: {error.read().decode(errors='replace')[:300]}")


def score(rank, facts):
    """Score rank(name, lines, question) on every held-out sample. Returns facts with the results added."""
    rng = random.Random(7)
    samples(CALIBRATION_MODULES, CALIBRATION_FAILURES, rng)
    ranked = {}
    for index, (group, lines, question, gold) in enumerate(samples(HELDOUT_MODULES, HELDOUT_FAILURES, rng)):
        scores = rank(f"{group}{index}", lines, question)
        ranked.setdefault(group, []).append((recall(scores, gold), auc(scores, gold), text_needed(lines, scores, gold)))
    results = {f"{group} scores": {"samples": len(rows), "auc": round(statistics.mean(r[1] for r in rows), 3), "recall_at_25": round(statistics.mean(r[0] for r in rows), 3)} for group, rows in ranked.items()}
    return {**facts, "text_saved_at_90": saved_at_90([[r[2] for r in rows] for rows in ranked.values()]), "results": results}


def main():
    model = sys.argv[1]
    service, url = find(model)
    folder = pathlib.Path(__file__).parent / "bench" / "results"
    store = folder / f"{model}.json"
    answers = json.loads(store.read_text()) if store.exists() else {}

    def rank(name, lines, question):
        if "scores" not in answers.get(name, {}):
            answers[name] = ask(url, model, lines, question)
            store.write_text(json.dumps(answers), encoding="utf-8")
        return answers[name]["scores"]

    facts = score(rank, {"model": model, "service": service})
    times, tokens = [a["ms"] for a in answers.values()], sum(a["tokens"] for a in answers.values())
    facts |= {
        "median_ms": round(statistics.median(times)),
        "max_ms": max(times),
        "input_tokens": tokens,
    }
    (folder / f"model-{model}.json").write_text(json.dumps(facts, indent=1), encoding="utf-8")
    print(json.dumps(facts, indent=1))


if __name__ == "__main__":
    main()
