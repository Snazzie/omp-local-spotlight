"""Score Jev on the held-out line-ranking samples. Asks about every line of a sample in one request.

This sends the samples (Python standard library code and made-up logs) to OpenCode's cloud.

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

from calibrate import CALIBRATION_FAILURES, CALIBRATION_MODULES, HELDOUT_FAILURES, HELDOUT_MODULES, auc, recall, samples, saved_at_90, text_needed

URL = "https://opencode.ai/inference/go/systemone/v1/systemone"
LIST_PRICE_PER_MILLION = 0.042


def ask(model, lines, question):
    state = f"Goal: {question}\n\nTool output:\n" + "\n".join(f"{i}: {line}" for i, line in enumerate(lines, 1))
    questions = {f"l{i}": {"type": "noul", "instructions": f"Is line {i} one of the most important lines for the goal?"} for i in range(1, len(lines) + 1)}
    headers = {"Content-Type": "application/json", "User-Agent": "qwen-spotlight-eval/1.0", "Authorization": f"Bearer {os.environ['OPENCODE_API_KEY']}"}
    request = urllib.request.Request(URL, json.dumps({"model": model, "state": state, "questions": questions}).encode(), headers)
    began = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            reply = json.load(response)
        return {
            "scores": [reply["answers"][name]["noul"] for name in questions],
            "ms": round((time.perf_counter() - began) * 1000),
            "tokens": reply["usage"]["input_tokens"],
            "allowance": reply["usage"]["opencode"]["allowance"],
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
    folder = pathlib.Path(__file__).parent / "bench" / "results"
    store = folder / f"{model}.json"
    answers = json.loads(store.read_text()) if store.exists() else {}

    def rank(name, lines, question):
        if "scores" not in answers.get(name, {}):
            answers[name] = ask(model, lines, question)
            store.write_text(json.dumps(answers), encoding="utf-8")
        return answers[name]["scores"]

    facts = score(rank, {"model": model, "service": "OpenCode Go"})
    times, tokens = [a["ms"] for a in answers.values()], sum(a["tokens"] for a in answers.values())
    facts |= {
        "median_ms": round(statistics.median(times)),
        "max_ms": max(times),
        "input_tokens": tokens,
        "list_price_usd": round(tokens * LIST_PRICE_PER_MILLION / 1e6, 4),
        "go_allowance_usd": round(sum(a["allowance"] for a in answers.values()), 4),
    }
    (folder / f"model-{model}.json").write_text(json.dumps(facts, indent=1), encoding="utf-8")
    print(json.dumps(facts, indent=1))


if __name__ == "__main__":
    main()
