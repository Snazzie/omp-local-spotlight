"""Draw the README charts in bench/charts from the numbers in bench/results.

usage: charts.py
"""

import json
import pathlib
import statistics

HERE = pathlib.Path(__file__).parent
RESULTS = HERE / "results"
CHARTS = HERE / "charts"
MODELS = {
    "granite-1B": "Granite 4.0 1B (used)",
    "1.7B": "Qwen3 1.7B",
    "0.6B": "Qwen3 0.6B",
    "3.5-2B": "Qwen3.5 2B",
    "coder-1.5B": "Qwen2.5-Coder 1.5B",
    "3.5-0.8B": "Qwen3.5 0.8B",
    "coder-0.5B": "Qwen2.5-Coder 0.5B",
    "granite-350M": "Granite 4.0 350M",
}
USED, OTHER, NO_MODEL = "#1a7f37", "#4c8dd6", "#8c959f"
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

    ranking = load("2026-12-23-ranking-only")
    batches = [
        ("No ranking, batch 1", [row for row in ranking if row["arm"] == "off"], NO_MODEL),
        ("No ranking, batch 2", load("2026-12-23-no-ranking-repeat"), NO_MODEL),
        ("Qwen3 1.7B", [row for row in ranking if row["arm"] == "on"], OTHER),
        ("Granite 4.0 1B (used)", load("2026-12-23-granite-1B"), USED),
    ]
    tokens = [(label, sum(row["tokens"] for row in rows) / 1e6, c) for label, rows, c in batches]
    bars("tokens", "Total omp tokens per batch of 8 runs", "The two grey bars are the same setup, so the differences here are noise.", [(label, value, f"{value:.2f} M", c) for label, value, c in tokens], 2.6)
    calls = [(label, sum(row["model_calls"] for row in rows), c) for label, rows, c in batches]
    bars("calls", "Model calls per batch of 8 runs", "The two grey bars are the same setup, so the differences here are noise.", [(label, value, str(value), c) for label, value, c in calls], 170)


if __name__ == "__main__":
    main()
