"""Pick retrieval heads on labelled tool output, then compare with baselines on held-out output.

usage: calibrate.py [granite-1B|3.5-0.8B|3.5-2B|granite-350M|1.7B|0.6B|coder-1.5B|coder-0.5B]    (the first two rewrite the heads the server uses)
"""

import ast
import json
import math
import pathlib
import random
import re
import statistics
import sys
import sysconfig
import time

import torch

from model import MODELS, fetch
from scorer import BLANK_PROBE, KINDS, MODES, PROBE, Scorer, combine

STDLIB = pathlib.Path(sysconfig.get_paths()["stdlib"])
CALIBRATION_MODULES = "argparse ast calendar cgi configparser copy csv datetime difflib doctest ftplib gettext gzip heapq imaplib inspect locale mailbox nntplib optparse pdb pickle".split()
HELDOUT_MODULES = "platform plistlib poplib pprint pydoc random sched shutil smtplib socket statistics string subprocess tarfile telnetlib tempfile textwrap threading trace turtle uuid zipfile".split()
WINDOW = 300
RESULTS = pathlib.Path(__file__).parent / "bench" / "results"
SIZES = {
    "granite-1B": MODELS["granite-4.0-1b"],
    "3.5-0.8B": MODELS["qwen3.5-0.8b"],
    "3.5-2B": ("Qwen/Qwen3.5-2B-Base", "b1485b2fa6dfa1287294f269f5fb618e03d52d7c", RESULTS / "heads-3.5-2B.json"),
    "1.7B": ("Qwen/Qwen3-1.7B-Base", "ea980cb0a6c2ae4b936e82123acc929f1cec04c1", RESULTS / "heads-1.7B.json"),
    "0.6B": ("Qwen/Qwen3-0.6B-Base", "da87bfb608c14b7cf20ba1ce41287e8de496c0cd", RESULTS / "heads-0.6B.json"),
    "coder-1.5B": ("Qwen/Qwen2.5-Coder-1.5B", "df3ce67c0e24480f20468b6ef2894622d69eb73b", RESULTS / "heads-coder-1.5B.json"),
    "coder-0.5B": ("Qwen/Qwen2.5-Coder-0.5B", "8123ea2e9354afb7ffcc6c8641d1b2f5ecf18301", RESULTS / "heads-coder-0.5B.json"),
    "granite-350M": ("ibm-granite/granite-4.0-350m-base", "a50b46cef21c8a86b15f0496cb794487a78a910b", RESULTS / "heads-granite-350M.json"),
}

CALIBRATION_FAILURES = [
    ("Why did the test run fail?", ["    def test_total(self):", ">       assert cart.total() == 30", "E       assert 27 == 30", "tests/test_cart.py:41: AssertionError"]),
    ("Why did the build stop?", ["src/api/user.ts(88,14): TS2339: Property 'emial' does not exist on type 'User'.", "88     return user.emial;"]),
    ("Why did the install fail?", ["npm ERR! code ERESOLVE", "npm ERR! Found: react@19.0.0", "npm ERR! peer react@\"^18\" from old-widgets@2.1.0"]),
    ("Why did the server not start?", ["listen tcp 0.0.0.0:8080: bind: address already in use", "server exited with status 1"]),
]
HELDOUT_FAILURES = [
    ("What broke the compile?", ["error[E0382]: borrow of moved value: `config`", "  --> src/main.rs:52:20", "52 |     start(&config);", "   |           ^^^^^^^ value borrowed here after move"]),
    ("Why does the job crash?", ["Traceback (most recent call last):", '  File "/app/jobs/sync.py", line 73, in run', '    owner = row["owner_id"]', "KeyError: 'owner_id'"]),
    ("Why was the deploy rejected?", ["denied: quota exceeded for region eu-west-1 (limit 20, requested 24)"]),
    ("Which migration problem stops startup?", ['relation "invoices_v2" does not exist at character 15', "STATEMENT: SELECT id FROM invoices_v2 LIMIT 1"]),
]


def noise(rng, n):
    word = lambda: rng.choice("user cart order error retry parser cache token session invoice config upload failure mailer".split())
    shapes = [
        lambda: f"tests/test_{word()}.py::test_{word()}_{word()}_handling PASSED [{rng.randint(1, 99):3d}%]",
        lambda: f"   Compiling {word()}-{word()} v0.{rng.randint(1, 30)}.{rng.randint(0, 9)}",
        lambda: f"2026-12-{rng.randint(1, 28):02d}T10:{rng.randint(0, 59):02d}:07Z INFO {word()}: finished in {rng.randint(2, 900)}ms, 0 errors",
        lambda: f"warning: `{word()}_{word()}` is deprecated, use `{word()}` instead",
        lambda: f"Downloading {word()}_{word()}-{rng.randint(1, 9)}.2.0-py3-none-any.whl ({rng.randint(10, 900)} kB)",
        lambda: f"GET /api/{word()}/{rng.randint(1, 9999)} 200 {rng.randint(1, 80)}ms",
    ]
    return [rng.choice(shapes)() for _ in range(n)]


def log_samples(failures, count, rng):
    for i in range(count):
        question, planted = failures[i % len(failures)]
        lines = noise(rng, rng.randint(80, 300))
        at = rng.randint(5, len(lines) - 5)
        yield "log", lines[:at] + planted + lines[at:], question, set(range(at, at + len(planted)))


def code_samples(modules, per_module, rng):
    for module in modules:
        path = STDLIB / f"{module}.py"
        if not path.exists():
            continue
        source = path.read_text(encoding="utf-8", errors="replace")
        lines = source.splitlines()
        found = []
        for node in ast.walk(ast.parse(source)):
            if not isinstance(node, ast.FunctionDef):
                continue
            doc = ast.get_docstring(node)
            if doc and len(doc.split("\n")[0]) >= 30 and 6 <= node.end_lineno - node.body[0].end_lineno <= 40:
                found.append((node, doc.split("\n")[0]))
        for node, summary in rng.sample(found, min(per_module, len(found))):
            doc_node = node.body[0]
            hidden = set(range(doc_node.lineno - 1, doc_node.end_lineno))
            first, last = node.lineno - 1, node.end_lineno
            start = max(0, first - rng.randint(0, WINDOW - 60))
            shown = [i for i in range(start, min(len(lines), start + WINDOW)) if i not in hidden]
            gold = {at for at, i in enumerate(shown) if first <= i < last and lines[i].strip()}
            yield "code", [lines[i] for i in shown], f"Which code does this: {summary}", gold


def line_samples(modules, per_module, rng):
    """A comment is the question; the code line it sat above is the answer."""
    for module in modules:
        path = STDLIB / f"{module}.py"
        if not path.exists():
            continue
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        comment = lambda i: lines[i].strip().startswith("#")
        found = [
            i
            for i in range(1, len(lines) - 1)
            if comment(i) and not comment(i - 1) and not comment(i + 1) and lines[i + 1].strip() and 25 <= len(lines[i].strip()) <= 90
        ]
        for i in rng.sample(found, min(per_module, len(found))):
            start = max(0, i - rng.randint(0, WINDOW - 60))
            shown = [j for j in range(start, min(len(lines), start + WINDOW)) if j != i]
            yield "line", [lines[j] for j in shown], lines[i].strip("# \t"), {shown.index(i + 1)}


def samples(modules, failures, rng):
    return [*code_samples(modules, 3, rng), *line_samples(modules, 3, rng), *log_samples(failures, 40, rng)]


def auc(scores, gold):
    order = sorted(range(len(scores)), key=scores.__getitem__)
    ranks, i = [0.0] * len(scores), 0
    while i < len(order):
        j = i
        while j < len(order) and scores[order[j]] == scores[order[i]]:
            j += 1
        for k in range(i, j):
            ranks[order[k]] = (i + j + 1) / 2
        i = j
    positives = len(gold)
    return (sum(ranks[g] for g in gold) - positives * (positives + 1) / 2) / (positives * (len(scores) - positives))


def auc_per_head(attention, gold):
    """attention: [..., lines]. Ties are rare in float attention, so plain ranks suffice."""
    ranks = attention.argsort(-1).argsort(-1).float() + 1
    positives, total = len(gold), attention.shape[-1]
    return (ranks[..., sorted(gold)].sum(-1) - positives * (positives + 1) / 2) / (positives * (total - positives))


def recall(scores, gold, share=0.25):
    keep = sorted(range(len(scores)), key=lambda i: -scores[i])[: max(1, round(len(scores) * share))]
    return len(gold & set(keep)) / len(gold)


def bm25(lines, question):
    split = lambda text: re.findall(r"[a-z]+|\d+", re.sub(r"([a-z])([A-Z])", r"\1 \2", text).lower())
    docs, terms = [split(line) for line in lines], set(split(question))
    average = sum(map(len, docs)) / len(docs) or 1
    idf = {t: math.log(1 + (len(docs) - n + 0.5) / (n + 0.5)) for t in terms for n in [sum(t in d for d in docs)]}
    return [
        sum(idf[t] * d.count(t) * 2.2 / (d.count(t) + 1.2 * (0.25 + 0.75 * len(d) / average)) for t in terms if t in d)
        for d in docs
    ]


def calibrate(calibration, folder, heads_file):
    scorer = Scorer(folder)
    total = scorer.depth

    per_head = {}
    cached = []
    for group, lines, question, gold in calibration:
        (asked, blank), _ = scorer.features(lines, [PROBE.replace("{intent}", question), BLANK_PROBE])
        shared = [x / x.sum(-1, keepdim=True).clamp_min(1e-9) for x in (asked, blank)]
        lift = (shared[0] + 0.1 / len(lines)) / (shared[1] + 0.1 / len(lines))
        for mode, values in {"raw": asked, "lift": lift, "both": shared[0] * lift}.items():
            per_head.setdefault((mode, group), []).append(auc_per_head(values, gold).cpu())
        cached.append((group, asked.cpu(), blank.cpu(), gold))
    groups = sorted({group for _, group in per_head})

    best = None
    for depth in [round(total * share) for share in (0.36, 0.5, 0.64, 0.78, 1)]:
        depth_best = None
        for mode in MODES:
            quality = sum(torch.stack(per_head[mode, group]).mean(0) for group in groups)
            for k, kind in enumerate(KINDS):
                order = quality[:depth, k].flatten().argsort(descending=True).tolist()
                for count in (1, 4, 8, 16):
                    chosen = [divmod(i, quality.shape[2]) for i in order[:count]]
                    layers, heads = map(list, zip(*chosen))
                    by_group = {}
                    for group, asked, blank, gold in cached:
                        values = combine(asked[layers, k, heads], blank[layers, k, heads], mode)
                        by_group.setdefault(group, []).append(auc_per_head(values, gold).item())
                    value = statistics.mean(statistics.mean(v) for v in by_group.values())
                    if depth_best is None or value > depth_best["calibration_auc"]:
                        depth_best = {"kind": kind, "mode": mode, "heads": chosen, "calibration_auc": value}
        print(f"layers<={depth}: {depth_best['mode']} {depth_best['kind']} x{len(depth_best['heads'])} calibration AUC {depth_best['calibration_auc']:.3f}")
        if best is None or depth_best["calibration_auc"] > best["calibration_auc"] + 0.005:
            best = depth_best
    heads_file.write_text(json.dumps(best, indent=1))
    print("chosen", best)
    del scorer, cached
    torch.cuda.empty_cache()


def text_needed(lines, scores, gold):
    """For each relevant line, the share of the text kept once it is included, best lines first."""
    total, used, needed = sum(len(line) + 1 for line in lines), 0, []
    for i in sorted(range(len(lines)), key=lambda i: -scores[i]):
        used += len(lines[i]) + 1
        if i in gold:
            needed.append(used / total)
    return needed


def saved_at_90(groups):
    """Percent of the text that can be cut, in steps of 0.5, while 90% of the relevant lines survive."""
    for step in range(1, 201):
        kept = [statistics.mean(sum(n <= step / 200 + 1e-9 for n in needed) / len(needed) for needed in group) for group in groups]
        if statistics.mean(kept) >= 0.9:
            return 100 - step / 2
    return 0


def main():
    size = sys.argv[1] if len(sys.argv) > 1 else "granite-1B"
    model, revision, heads_file = SIZES[size]
    folder = fetch(model, revision)
    rng = random.Random(7)
    calibration = samples(CALIBRATION_MODULES, CALIBRATION_FAILURES, rng)
    heldout = samples(HELDOUT_MODULES, HELDOUT_FAILURES, rng)
    calibrate(calibration, folder, heads_file)
    scorer = Scorer(folder, heads_file)
    scorer.score(heldout[0][1], [PROBE])
    torch.cuda.reset_peak_memory_stats()
    results, times, sizes, needed = {}, [], [], {}
    for group, lines, question, gold in heldout:
        torch.cuda.synchronize()
        began = time.perf_counter()
        (scores,), tokens = scorer.score(lines, [PROBE.replace("{intent}", question)])
        times.append((time.perf_counter() - began) * 1000)
        sizes.append(tokens)
        needed.setdefault(group, []).append(text_needed(lines, scores, gold))
        middle = len(lines) / 2
        for name, values in {
            "attention": scores,
            "bm25": bm25(lines, question),
            "head+tail": [abs(i - middle) for i in range(len(lines))],
        }.items():
            results.setdefault((group, name), []).append((auc(values, gold), recall(values, gold)))
    print(f"\nheld-out: {len(heldout)} samples; layers run: {len(scorer.model.layers)}")
    summary = {}
    for (group, name), rows in sorted(results.items()):
        aucs, recalls = zip(*rows)
        summary[f"{group} {name}"] = {"samples": len(rows), "auc": round(statistics.mean(aucs), 3), "recall_at_25": round(statistics.mean(recalls), 3)}
        print(f"{group:5} {name:10} n={len(rows):3} AUC {statistics.mean(aucs):.3f}  recall@25% {statistics.mean(recalls):.3f}")
    print(f"latency ms: median {statistics.median(times):.0f}, max {max(times):.0f}; tokens: median {statistics.median(sizes):.0f}, max {max(sizes)}")
    peak = torch.cuda.max_memory_allocated() / 1e9
    print(f"peak VRAM {peak:.2f} GB")
    facts = {"model": model, "revision": revision, "gpu": torch.cuda.get_device_name(), "median_ms": round(statistics.median(times)), "max_ms": round(max(times)), "peak_gpu_gb": round(peak, 2), "text_saved_at_90": saved_at_90(needed.values())}
    (RESULTS / f"model-{size}.json").write_text(json.dumps({**facts, "results": summary}, indent=1))


if __name__ == "__main__":
    main()
