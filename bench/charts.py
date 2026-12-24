"""Draw the README charts in bench/charts from the numbers in bench/results.

usage: charts.py
"""

import json
import math
import pathlib
import random
import statistics

from onoff import new_tokens

HERE = pathlib.Path(__file__).parent
RESULTS = HERE / "results"
CHARTS = HERE / "charts"
MODELS = {
    "granite-1B": "Granite 4.0 1B (option)",
    "1.7B": "Qwen3 1.7B (default)",
    "0.6B": "Qwen3 0.6B",
    "3.5-2B": "Qwen3.5 2B",
    "coder-1.5B": "Qwen2.5-Coder 1.5B",
    "3.5-0.8B": "Qwen3.5 0.8B (option)",
    "coder-0.5B": "Qwen2.5-Coder 0.5B",
    "granite-350M": "Granite 4.0 350M",
    "jev-1.16": "Jev 1.16",
    "jev-1.14": "Jev 1.14",
    "swe-pruner": "SWE-Pruner",
    "jina-v3": "jina-reranker-v3",
    "open-provence": "OpenProvence xsmall",
}
JEV = ("jev-1.16", "jev-1.14")
RERANKERS = (*JEV, "swe-pruner", "jina-v3", "open-provence")
USED, OTHER, NO_MODEL, CLOUD = "#1a7f37", "#4c8dd6", "#8c959f", "#bc4c00"
LEFT, BAR_SPACE, ROW = 210, 460, 32


def bars(name, title, note, rows, top):
    """rows: (label, value, shown text, colour)"""
    height = 84 + ROW * len(rows)
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 {height}" width="760" height="{height}" role="img" aria-label="{title}" font-family="-apple-system, Segoe UI, Helvetica, Arial, sans-serif" font-size="14" fill="#1f2328">',
        f'<rect width="760" height="{height}" rx="8" fill="#ffffff"/>',
        f'<text x="20" y="32" font-size="17" font-weight="600">{title}</text>',
        f'<text x="20" y="53" font-size="13" fill="#59636e">{note}</text>',
    ]
    for i, (label, value, text, colour) in enumerate(rows):
        y, width = 70 + ROW * i, BAR_SPACE * value / top
        out.append(f'<text x="{LEFT - 10}" y="{y + 17}" text-anchor="end">{label}</text>')
        out.append(f'<rect x="{LEFT}" y="{y}" width="{width:.1f}" height="24" rx="3" fill="{colour}"/>')
        out.append(f'<text x="{LEFT + width + 8:.1f}" y="{y + 17}">{text}</text>')
    CHARTS.mkdir(exist_ok=True)
    (CHARTS / f"{name}.svg").write_text("\n".join([*out, "</svg>", ""]), encoding="utf-8", newline="\n")


def scatter(name, title, note, points):
    """points: (label, milliseconds, percent saved, colour, side the label goes on)"""
    x = lambda ms: 70 + ms * 1.4
    y = lambda saved: 490 - saved * 4.1
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 550" width="760" height="550" role="img" aria-label="{title}" font-family="-apple-system, Segoe UI, Helvetica, Arial, sans-serif" font-size="14" fill="#1f2328">',
        '<rect width="760" height="550" rx="8" fill="#ffffff"/>',
        f'<text x="20" y="32" font-size="17" font-weight="600">{title}</text>',
        f'<text x="20" y="53" font-size="13" fill="#59636e">{note}</text>',
    ]
    for saved in range(0, 101, 20):
        out.append(f'<path d="M70 {y(saved)}H730" stroke="#d1d9e0"/><text x="60" y="{y(saved) + 5}" text-anchor="end" fill="#59636e">{saved}%</text>')
    for ms in range(0, 451, 50):
        out.append(f'<text x="{x(ms)}" y="512" text-anchor="middle" fill="#59636e">{ms} ms</text>')
    out.append('<text x="400" y="536" text-anchor="middle" fill="#59636e">Time added per tool output (further left is faster)</text>')
    for label, ms, saved, colour, side in points:
        shift, anchor = (12, "start") if side == "right" else (-12, "end")
        out.append(f'<circle cx="{x(ms)}" cy="{y(saved)}" r="7" fill="{colour}"/>')
        out.append(f'<text x="{x(ms) + shift}" y="{y(saved) + 5}" text-anchor="{anchor}">{label}</text>')
    (CHARTS / f"{name}.svg").write_text("\n".join([*out, "</svg>", ""]), encoding="utf-8", newline="\n")


def change(runs, arm, field, base="no-spotlight"):
    """Change in the total against another setup, and its 95% range from resampling the runs of each bug."""
    groups = {}
    for row in runs:
        if row["arm"] in (arm, base):
            groups.setdefault((row["task"], row["arm"]), []).append(row[field])
    total = lambda sample, which: sum(sum(values) for (_, name), values in sample.items() if name == which)
    percent = lambda sample: 100 * (total(sample, arm) / total(sample, base) - 1)
    pick = random.Random(1)
    resampled = sorted(percent({key: pick.choices(values, k=len(values)) for key, values in groups.items()}) for _ in range(5000))
    return percent(groups), resampled[125], resampled[4875]


def changes(name, title, note, rows):
    """rows: (label, (percent change, low, high), colour)"""
    height = 118 + 38 * len(rows)
    edge = 10 * math.ceil(max(abs(end) for _, (_, low, high), _ in rows for end in (low, high)) / 10)
    scale = 240 / edge
    x = lambda percent: 455 + percent * scale
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 {height}" width="760" height="{height}" role="img" aria-label="{title}" font-family="-apple-system, Segoe UI, Helvetica, Arial, sans-serif" font-size="14" fill="#1f2328">',
        f'<rect width="760" height="{height}" rx="8" fill="#ffffff"/>',
        f'<text x="20" y="32" font-size="17" font-weight="600">{title}</text>',
        f'<text x="20" y="53" font-size="13" fill="#59636e">{note}</text>',
    ]
    for percent in sorted({*range(0, edge + 1, 20), *range(0, -edge - 1, -20)}):
        out.append(f'<path d="M{x(percent)} 70V{height - 34}" stroke="#d1d9e0"/>')
        out.append(f'<text x="{x(percent)}" y="{height - 13}" text-anchor="middle" fill="#59636e">{f"{percent:+d}%" if percent else "no Spotlight"}</text>')
    for i, (label, (value, low, high), fill) in enumerate(rows):
        y = 76 + 38 * i
        out.append(f'<text x="{LEFT - 15}" y="{y + 18}" text-anchor="end">{label}</text>')
        out.append(f'<rect x="{min(x(value), x(0)):.1f}" y="{y}" width="{abs(value) * scale:.1f}" height="26" fill="{fill}"/>')
        out.append(f'<path d="M{x(low):.1f} {y + 13}H{x(high):.1f}M{x(low):.1f} {y + 8}v10M{x(high):.1f} {y + 8}v10" stroke="#1f2328" stroke-width="1.5" stroke-opacity="0.55" fill="none"/>')
        out.append(f'<text x="742" y="{y + 18}" text-anchor="end" font-weight="600">{value:+.0f}%</text>')
    out.append(f'<path d="M{x(0)} 70V{height - 34}" stroke="#1f2328" stroke-width="2"/>')
    (CHARTS / f"{name}.svg").write_text("\n".join([*out, "</svg>", ""]), encoding="utf-8", newline="\n")


def load(name):
    return json.loads((RESULTS / f"{name}.json").read_text(encoding="utf-8"))


def kept(facts, method):
    return 100 * statistics.mean(facts["results"][f"{test} {method}"]["recall_at_25"] for test in ("code", "line", "log"))


def main():
    facts = {key: load(f"model-{key}") for key in MODELS}
    colour = lambda key: USED if key == "1.7B" else CLOUD if key in JEV else OTHER

    quality = [(MODELS[key], kept(facts[key], "scores" if key in RERANKERS else "attention"), colour(key)) for key in MODELS]
    quality += [("Keyword search", kept(facts["1.7B"], "bm25"), NO_MODEL), ("Start and end", kept(facts["1.7B"], "head+tail"), NO_MODEL)]
    quality = sorted(((label, 100 - value, c) for label, value, c in quality), key=lambda row: row[1])
    bars("quality-vs-no-spotlight", "Relevant text lost against no Spotlight", "No Spotlight loses 0% but cuts nothing. Each row cuts 75% of the lines. Shorter is better.", [(label, value, f"{value:.0f}%", c) for label, value, c in quality], 100)

    speed = sorted(MODELS, key=lambda key: facts[key]["median_ms"])
    bars("speed-vs-no-spotlight", "Time added per tool output against no Spotlight", "No Spotlight adds 0 ms. Median, about 300 lines. RTX 3080 Ti, except Jev (includes the network). Shorter is better.", [(MODELS[key], facts[key]["median_ms"], f"+{facts[key]['median_ms']} ms", colour(key)) for key in speed], 440)

    points = [(MODELS[key], facts[key]["median_ms"], facts[key]["text_saved_at_90"], colour(key), "left" if key in ("granite-1B", "granite-350M", "0.6B", "coder-1.5B", *JEV) else "right") for key in MODELS]
    points.append(("No Spotlight", 0, 0, NO_MODEL, "right"))
    scatter("speed-saving-vs-no-spotlight", "Text cut and time added against no Spotlight", "Tool output that can be cut while 90% of the relevant lines survive. Top left is best.", points)

    runs = [row | {"tokens_new": new_tokens(row)} for row in load("omp-runs")]
    names = MODELS | {"none": "Trimming, no ranking"}
    arms = {row["arm"] for row in runs} - {"no-spotlight"}
    for name, field, title in (("new-tokens-vs-no-spotlight", "tokens_new", "Change in new tokens"), ("cache-reads-vs-no-spotlight", "tokens_cacheRead", "Change in cache re-reads"), ("calls-vs-no-spotlight", "model_calls", "Change in model calls")):
        rows = sorted(((names[key], change(runs, key, field), NO_MODEL if key == "none" else colour(key)) for key in arms), key=lambda row: row[1])
        changes(name, f"{title} against no Spotlight", "omp totals over 20 runs each. Thin lines are the likely range. Left is better.", rows)


if __name__ == "__main__":
    main()
