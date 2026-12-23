"""Draw the README charts in bench/charts from the numbers in bench/results.

usage: charts.py
"""

import json
import pathlib
import random
import statistics

HERE = pathlib.Path(__file__).parent
RESULTS = HERE / "results"
CHARTS = HERE / "charts"
MODELS = {
    "granite-1B": "Granite 4.0 1B (default)",
    "1.7B": "Qwen3 1.7B",
    "0.6B": "Qwen3 0.6B",
    "3.5-2B": "Qwen3.5 2B",
    "coder-1.5B": "Qwen2.5-Coder 1.5B",
    "3.5-0.8B": "Qwen3.5 0.8B (option)",
    "coder-0.5B": "Qwen2.5-Coder 0.5B",
    "granite-350M": "Granite 4.0 350M",
}
USED, OTHER, NO_MODEL = "#1a7f37", "#4c8dd6", "#8c959f"
TOKENS = "#d1762a"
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
    x = lambda ms: 70 + (ms - 100) * 3
    y = lambda saved: 380 - (saved - 40) * 7.5
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 440" width="760" height="440" role="img" aria-label="{title}" font-family="-apple-system, Segoe UI, Helvetica, Arial, sans-serif" font-size="14" fill="#1f2328">',
        '<rect width="760" height="440" rx="8" fill="#ffffff"/>',
        f'<text x="20" y="32" font-size="17" font-weight="600">{title}</text>',
        f'<text x="20" y="53" font-size="13" fill="#59636e">{note}</text>',
    ]
    for saved in range(40, 81, 10):
        out.append(f'<path d="M70 {y(saved)}H730" stroke="#d1d9e0"/><text x="60" y="{y(saved) + 5}" text-anchor="end" fill="#59636e">{saved}%</text>')
    for ms in range(100, 301, 50):
        out.append(f'<text x="{x(ms)}" y="402" text-anchor="middle" fill="#59636e">{ms} ms</text>')
    out.append('<text x="400" y="426" text-anchor="middle" fill="#59636e">Median time per ranking (further left is faster)</text>')
    for label, ms, saved, colour, side in points:
        shift, anchor = (12, "start") if side == "right" else (-12, "end")
        out.append(f'<circle cx="{x(ms)}" cy="{y(saved)}" r="7" fill="{colour}"/>')
        out.append(f'<text x="{x(ms) + shift}" y="{y(saved) + 5}" text-anchor="{anchor}">{label}</text>')
    (CHARTS / f"{name}.svg").write_text("\n".join([*out, "</svg>", ""]), encoding="utf-8", newline="\n")


def change(runs, arm, field):
    """Change in the total against no ranking, and its 95% range from resampling the runs of each bug."""
    groups = {}
    for row in runs:
        if row["arm"] in (arm, "none"):
            groups.setdefault((row["task"], row["arm"]), []).append(row[field])
    total = lambda sample, which: sum(sum(values) for (_, name), values in sample.items() if name == which)
    percent = lambda sample: 100 * (total(sample, arm) / total(sample, "none") - 1)
    pick = random.Random(1)
    resampled = sorted(percent({key: pick.choices(values, k=len(values)) for key, values in groups.items()}) for _ in range(5000))
    return percent(groups), resampled[125], resampled[4875]


def comparison(name, title, note, rows):
    """rows: (label, change in model calls, change in tokens), each change as (value, low, high)"""
    height = 130 + 46 * len(rows)
    x = lambda percent: 455 + percent * 8
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 {height}" width="760" height="{height}" role="img" aria-label="{title}" font-family="-apple-system, Segoe UI, Helvetica, Arial, sans-serif" font-size="14" fill="#1f2328">',
        f'<rect width="760" height="{height}" rx="8" fill="#ffffff"/>',
        f'<text x="20" y="32" font-size="17" font-weight="600">{title}</text>',
        f'<text x="20" y="53" font-size="13" fill="#59636e">{note}</text>',
        f'<circle cx="28" cy="76" r="6" fill="{OTHER}"/><text x="42" y="81">Model calls</text><circle cx="142" cy="76" r="6" fill="{TOKENS}"/><text x="156" y="81">Tokens</text>',
    ]
    for percent in range(-30, 31, 10):
        style = 'stroke="#59636e" stroke-width="2"' if percent == 0 else 'stroke="#d1d9e0"'
        out.append(f'<path d="M{x(percent)} 96V{height - 30}" {style}/>')
        out.append(f'<text x="{x(percent)}" y="{height - 11}" text-anchor="middle" fill="#59636e">{f"{percent:+d}%" if percent else "no ranking"}</text>')
    for i, (label, *changes) in enumerate(rows):
        top = 106 + 46 * i
        out.append(f'<text x="{LEFT - 15}" y="{top + 18}" text-anchor="end">{label}</text>')
        for offset, fill, (value, low, high) in zip((4, 22), (OTHER, TOKENS), changes):
            y = top + offset
            out.append(f'<path d="M{x(low):.1f} {y}H{x(high):.1f}" stroke="{fill}" stroke-width="3" stroke-opacity="0.45"/><circle cx="{x(value):.1f}" cy="{y}" r="6" fill="{fill}"/>')
    (CHARTS / f"{name}.svg").write_text("\n".join([*out, "</svg>", ""]), encoding="utf-8", newline="\n")


def load(name):
    return json.loads((RESULTS / f"{name}.json").read_text(encoding="utf-8"))


def kept(facts, method):
    return 100 * statistics.mean(facts["results"][f"{test} {method}"]["recall_at_25"] for test in ("code", "line", "log"))


def main():
    facts = {key: load(f"model-{key}") for key in MODELS}
    colour = lambda key: USED if key == "granite-1B" else OTHER

    quality = [(MODELS[key], kept(facts[key], "attention"), colour(key)) for key in MODELS]
    quality += [("Keyword search", kept(facts["1.7B"], "bm25"), NO_MODEL), ("Start and end", kept(facts["1.7B"], "head+tail"), NO_MODEL)]
    quality.sort(key=lambda row: -row[1])
    bars("quality", "Relevant text kept", "Keeping the top 25% of lines, average of three tests. Higher is better.", [(label, value, f"{value:.0f}%", c) for label, value, c in quality], 100)

    speed = sorted(MODELS, key=lambda key: facts[key]["median_ms"])
    bars("speed", "Median time per ranking", "RTX 3080 Ti, about 2,600 tokens. Lower is better.", [(MODELS[key], facts[key]["median_ms"], f"{facts[key]['median_ms']} ms", colour(key)) for key in speed], 300)

    points = [(MODELS[key], facts[key]["median_ms"], facts[key]["text_saved_at_90"], colour(key), "left" if key in ("granite-1B", "coder-1.5B") else "right") for key in MODELS]
    scatter("speed-saving", "Speed against text saved", "Tool output that can be cut while 90% of the relevant lines survive. Top left is best.", points)

    runs = load("omp-runs")
    for name, field, title, unit in (("calls", "model_calls", "Model calls", 1), ("tokens", "tokens", "Total tokens", 1e6)):
        totals = {}
        for row in runs:
            totals[row["arm"]] = totals.get(row["arm"], 0) + row[field] / unit
        baseline = totals.pop("none")
        shown = lambda value: f"{value:.0f}" if unit == 1 else f"{value:.2f} M"
        rows = [("No ranking", baseline, shown(baseline), NO_MODEL)]
        for key in sorted(totals, key=totals.get):
            rows.append((MODELS[key], totals[key], f"{shown(totals[key])} ({100 * (totals[key] / baseline - 1):+.0f}%)", colour(key)))
        bars(name, f"{title} in omp against no ranking", "Total of 20 runs each. Every difference here is within the noise. Lower is better.", rows, 1.2 * max(row[1] for row in rows))

    arms = {row["arm"] for row in runs} - {"none"}
    compared = sorted(((MODELS[key], change(runs, key, "model_calls"), change(runs, key, "tokens")) for key in arms), key=lambda row: row[1])
    comparison("omp-comparison", "Change in omp against no ranking", "Dots are 20-run totals, lines are the likely range. Left is better. Every line crosses zero.", compared)


if __name__ == "__main__":
    main()
