"""Rank lines with a System One model. This sends the lines, the goal and the context to the model's provider."""

import http.client
import json
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

LINES_PER_REQUEST = 300
REQUESTS_AT_ONCE = 16


class CloudError(Exception):
    def __init__(self, reason, bad_key=False):
        super().__init__(reason)
        self.bad_key = bad_key


def ask(url, model, lines, question, key, timeout):
    state = f"Goal: {question}\n\nTool output:\n" + "\n".join(f"{i}: {line}" for i, line in enumerate(lines, 1))
    names = [f"l{i}" for i in range(1, len(lines) + 1)]
    questions = {name: {"type": "noul", "instructions": f"Is line {name[1:]} one of the most important lines for the goal?"} for name in names}
    headers = {"Content-Type": "application/json", "User-Agent": "omp-local-spotlight-ranking", "Authorization": f"Bearer {key}"}
    request = urllib.request.Request(url, json.dumps({"model": model, "state": state, "questions": questions}).encode(), headers)
    with urllib.request.urlopen(request, timeout=timeout) as response:
        reply = json.load(response)
    return [reply["answers"][name]["noul"] for name in names], (reply.get("usage") or {}).get("input_tokens") or 0


def goal_of(probe):
    return probe.removeprefix("To get ").split(", the key line is:")[0]


class Scorer:
    def __init__(self, url, model, key):
        self.url = url
        self.model = model
        self.key = key
        self.pool = ThreadPoolExecutor(REQUESTS_AT_ONCE)

    def score(self, items, probes, context, deadline):
        goals = ["\n".join(filter(None, (goal_of(probe), context))) for probe in probes]
        starts = range(0, len(items), LINES_PER_REQUEST)
        remaining = max(0.01, deadline - time.monotonic())
        jobs = [(goal, start) for goal in goals for start in starts]
        try:
            parts = list(self.pool.map(lambda job: ask(self.url, self.model, items[job[1] : job[1] + LINES_PER_REQUEST], job[0], self.key, remaining), jobs, timeout=remaining))
        except TimeoutError as error:
            raise TimeoutError("no answer from the provider") from error
        except urllib.error.HTTPError as error:
            raise CloudError(f"the provider answered HTTP {error.code}", bad_key=error.code == 401) from error
        except (OSError, http.client.HTTPException, ValueError, KeyError, TypeError) as error:
            raise CloudError(f"request failed: {type(error).__name__}") from error
        per_goal = len(starts)
        scores = [[score for part, _ in parts[i : i + per_goal] for score in part] for i in range(0, len(parts), per_goal)]
        return scores, sum(tokens for _, tokens in parts)
