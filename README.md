# omp-local-spotlight

Private, local ranking of tool output for [omp](https://omp.sh).

omp can trim long tool output (files, logs, search results) down to the lines that matter before your model reads it. To choose those lines, it normally sends the output to Stencil Spotlight, a cloud service. This plugin does the ranking on your own GPU instead.

## Privacy

- **Ranking stays on your machine.** Tool output, your task and the command are sent only to `127.0.0.1`.
- **No cloud fallback.** If the local server is off, busy or slow, omp uses its own rules without ranking. Turning the plugin off turns Spotlight off; it does not switch back to Stencil.
- **Nothing is logged except sizes.** The server log holds line counts, token counts and timings, not content.

What this does not cover:

- Your main model still receives your prompts and the trimmed tool output. Use a local model as well if nothing may leave your machine.
- The first start downloads Python packages and [Qwen3-1.7B-Base](https://huggingface.co/Qwen/Qwen3-1.7B-Base). Later starts may contact Hugging Face to check the model files; no tool output is sent.

## Requirements

- An NVIDIA GPU with about 4 GB of free memory
- [uv](https://docs.astral.sh/uv/) and about 6 GB of downloads
- omp with a Stencil credential: omp refuses to rank without one, even for a local server

Developed and tested only on Windows 11 with an RTX 3080 Ti and omp 19.8.11.

## Install

```sh
git clone https://github.com/Snazzie/omp-local-spotlight
cd omp-local-spotlight
omp plugin link .
```

Start a new omp session, then turn on **Local Spotlight Ranking** at the top of `/settings` → **Tools**, or run:

```
/local-spotlight on
/local-spotlight off
/local-spotlight status
```

All sessions share one server. It starts when needed and exits after 30 minutes without a request.

To also keep `omp spot` and sessions without the plugin on the local server:

```sh
omp config set spotlight.url http://127.0.0.1:8791/v1/spotlight
```

## How it works

The server reads the output with the first 21 of 28 layers of Qwen3-1.7B, followed by the question omp is asking. It generates no text. Four attention heads show which lines the model looks back at, and those lines score highest. `calibrate.py` picked the heads on separate samples.

## Benchmarks

### Ranking quality

How much of the relevant text survives when only the top 25% of lines are kept, on 161 held-out samples:

| Method | Find a function | Find one line | Find the error in a log |
|---|---|---|---|
| **Local ranking** | **75%** | **95%** | **100%** |
| Keyword search (BM25) | 45% | 53% | 13% |
| Keep start and end | 15% | 23% | 10% |

Median 269 ms, slowest 524 ms, peak GPU memory 3.6 GB, on an otherwise idle RTX 3080 Ti.

**Method.** Function and single-line samples are 300-line windows of Python standard library code. The question is the function's docstring or a line's comment, which is removed from the text. Log samples are generated noise with a real-looking error planted inside. The heads were chosen on different modules and different errors from the ones tested. Python's standard library is probably in the model's training data, and the logs are synthetic, so expect lower scores on your own code.

Reproduce with `uv run calibrate.py`. This also rewrites `heads.json`.

### omp with ranking on and off

**There is no valid result yet.** In the first run a game was using the same GPU, and all 27 ranking calls timed out. "On" therefore measured omp's unranked trimming, not local ranking:

| | On (every ranking timed out) | Off |
|---|---|---|
| Solved within the time limit | 5 of 7 | 6 of 7 |
| Total tokens | 2.16 M | 1.97 M |
| Model calls | 139 | 116 |
| Tool output shown to the model | 222 k characters | 317 k characters |
| Median time | 108 s | 87 s |

Less tool output did not mean fewer tokens here, because the "on" runs made more model calls. Seven runs per side is too few to call any of these differences real. [Raw numbers](bench/results/2026-12-23-gpu-busy-invalid.json).

**Method**

- **Tasks:** four real bug fixes from [RaceIQ](https://github.com/SpeedHQ/RaceIQ), listed in [`bench/tasks.json`](bench/tasks.json). The agent gets the bug description and the code from just before the fix, without git history.
- **Scoring:** the tests from the original fix are added after the agent stops. They fail before the real fix and pass after it. A run that hits the 4-minute limit counts as unsolved.
- **Pairs:** each task runs with ranking on and off at the same time, two pairs at once, for about 10 minutes in total.
- **Model:** `subq-savant-1.4-free` at low effort, with the same prompt and tools on both sides and no personal rules or skills. The model is a cloud model; only the ranking is local.
- **Settings:** omp normally skips ranking on a random share of outputs. Both shares are set to 0.
- **Validity checks:** the script now refuses to start when ranking is slow, and marks a run invalid when more than 10% of rankings fail or an "off" run calls the server.

Reproduce on Windows with a clone of RaceIQ and [Bun](https://bun.sh):

```sh
uv run bench/onoff.py prep path/to/RaceIQ path/to/workdir
uv run bench/onoff.py run path/to/RaceIQ path/to/workdir
```

## Limits

- **Sharing the GPU makes ranking slow.** A game or another model can push it past omp's 5-second limit, and omp then trims without ranking. The server also slows the other program, so turn it off while gaming.
- **Very long outputs** (around 70,000 tokens) take 6 to 7 seconds, which is also past that limit.
- **Ranking can miss.** In the function test it dropped about a quarter of the relevant lines.
- **The settings row uses an omp internal**, so an omp update could hide it or stop the plugin from loading.
