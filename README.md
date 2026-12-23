# omp-local-spotlight-ranking

Private, local ranking of tool output for [omp](https://omp.sh).

omp can trim long tool output (files, logs, search results) down to the lines that matter before your model reads it. To choose those lines, it normally sends the output to Stencil Spotlight, a cloud service. This plugin does the ranking on your own GPU instead.

## Privacy

- **Ranking stays on your machine.** Tool output, your task and the command are sent only to `127.0.0.1`, and from there to another machine only if you set one.
- **No cloud fallback.** While local ranking is on and the local server is down, busy or slow, omp uses its own rules without ranking.
- **Off means Stencil.** Turning local ranking off returns omp to Stencil's cloud if omp's own **Spotlight Experiment** setting is on. The footer always shows which one is in use: `spotlight-ranking: local`, `stencil` or `off`.
- **Switching between them needs an omp restart.** omp fixes the ranking address when a session starts, so after a switch the open session ranks nothing.
- **Nothing is logged except sizes.** The server log holds line counts, token counts and timings, not content.

What this does not cover:

- Your main model still receives your prompts and the trimmed tool output. Use a local model as well if nothing may leave your machine.
- The first start downloads Python packages and [Qwen3-1.7B-Base](https://huggingface.co/Qwen/Qwen3-1.7B-Base). No tool output is sent. The model version is fixed, so later starts load it from disk without contacting Hugging Face.

## Requirements

- An NVIDIA GPU with about 4 GB of free memory, or an Apple Silicon Mac with macOS 14 or later (experimental, see [Limits](#limits)). Intel Macs are not supported
- [uv](https://docs.astral.sh/uv/) and about 6 GB of downloads. The plugin fetches the packages and the 3.4 GB model on first start and shows the model download as a percentage in the omp status bar
- omp with a Stencil credential: omp refuses to rank without one, even for a local server

Developed and tested only on Windows 11 with an RTX 3080 Ti and omp 19.8.11.

## Install

### Let omp install it

Paste this into omp:

```text
Install the omp plugin from https://github.com/Snazzie/omp-local-spotlight-ranking for me.

1. Read the Requirements and Privacy sections of its README.
2. Check that this computer has an NVIDIA GPU with about 4 GB of free memory (nvidia-smi) or is an Apple Silicon Mac, and that it has about 10 GB of free disk space and uv. If the GPU or disk space is missing, stop and tell me. If uv is missing, ask me before installing it from https://docs.astral.sh/uv/.
3. Run: omp plugin install github:Snazzie/omp-local-spotlight-ranking
4. Run: omp plugin doctor, and report any error for this plugin.

Do not turn the plugin on or change my other omp settings. When you are done, tell me to:
- restart omp and run /local-spotlight-ranking on, which downloads about 6 GB the first time
- wait until the footer shows "spotlight-ranking: local", and restart omp once more if it says "from next session"
- check that I am signed in to Stencil in omp, because omp does not rank without it
```

### Install it yourself

```sh
omp plugin install github:Snazzie/omp-local-spotlight-ranking
```

**Updating from v0.3.2 or earlier:** the setting is now `local-spotlight-ranking.enabled`, so turn it on again. Until you do, omp ranks with Stencil Cloud if Spotlight Experiment is on.

Start a new omp session, then turn on **Local Spotlight Ranking** at the top of `/settings` → **Tools**, or run:

```
/local-spotlight-ranking on
/local-spotlight-ranking off
/local-spotlight-ranking status
```

All sessions share one server. It starts when needed and exits after 30 minutes without a request.

### Use a faster machine on your network

On that machine, clone this repository and run:

```sh
uv run server.py --host 0.0.0.0
```

Allow port 8791 through its firewall for your private network. Then, on your PC, set **Local Spotlight Ranking: Preferred Server** in `/settings` → **Tools** to its address, for example `192.168.1.20`. A full `http://` or `https://` URL also works.

- Your PC still downloads the model and does the ranking itself when the other machine does not answer. It tries that machine again after 30 seconds.
- The model is loaded into your PC's GPU only when it is needed.
- The footer shows `spotlight-ranking: local (via 192.168.1.20)` while the other machine is in use.
- Your Stencil credential is not sent to it.

**The server has no password and plain `http` is not encrypted.** Anyone on that network can use it or read the tool output passing by, so do this only on a network you trust. Never open the port to the internet; use an SSH tunnel or VPN instead.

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

**Would a smaller model do?** The plugin uses Qwen3-1.7B. Qwen3-0.6B, with its own heads chosen the same way, on the same 161 samples:

| | 1.7B (used) | 0.6B |
|---|---|---|
| Find a function | 75% | 76% |
| Find one line | 95% (58 of 61) | 90% (55 of 61) |
| Find the error in a log | 100% | 100% |
| Median time | 196 ms | 153 ms |
| Peak GPU memory | 3.6 GB | 1.7 GB |

The only visible loss is three single-line samples, which is too few to say how large the real gap is. The log test is too easy to separate the two. Both ran one after the other on the RTX 3080 Ti; times vary between runs, which is why the 1.7B median differs from the one above. The effect of 0.6B on solved tasks or token use has not been tested.

Raw numbers: [1.7B](bench/results/model-1.7B.json), [0.6B](bench/results/model-0.6B.json). Reproduce with `uv run calibrate.py 1.7B` and `uv run calibrate.py 0.6B`.

**Is Qwen3.5 better?** Not for this. Same 161 samples, heads chosen the same way for each model:

| | Qwen3 1.7B (used) | Qwen3 0.6B | Qwen3.5 2B | Qwen3.5 0.8B |
|---|---|---|---|---|
| Find a function | 75% | 76% | 79% | 68% |
| Find one line | 95% (58 of 61) | 90% (55 of 61) | 82% (50 of 61) | 79% (48 of 61) |
| Find the error in a log | 100% | 100% | 100% | 100% |
| Median time | 196 ms | 153 ms | 275 ms | 243 ms |
| Slowest | 444 ms | 313 ms | 615 ms | 517 ms |
| Peak GPU memory | 3.6 GB | 1.7 GB | 3.7 GB | 2.0 GB |

Qwen3.5 2B scores slightly higher on functions, a gap small enough to be chance on 60 samples, and misses more single lines. Ranking needs full-attention layers, and only one in four Qwen3.5 layers is one, so there are fewer heads to choose from. That is a likely reason for the gap, not a tested one.

The Qwen3.5 times are not its best: the optional `flash-linear-attention` and `causal_conv1d` libraries were not installed, so it ran on slower fallback code. The Qwen3 times come from an earlier run on the same GPU.

Raw numbers: [Qwen3.5 2B](bench/results/model-3.5-2B.json), [Qwen3.5 0.8B](bench/results/model-3.5-0.8B.json). These used a modified copy of the scorer that is not in this repository, because Qwen3.5 stores its state differently, so `calibrate.py` cannot reproduce them as is.

**Compared with a cloud chat model.** On the same samples, asking `subq-savant-1.4-free` at low effort to pick the lines scored 90% (function), 84% (one line) and 100% (log). It took a median of 3.4 s and up to 47.9 s, against omp's 5-second limit. `eval_chat.py` runs this comparison and sends the samples to OpenCode; its [saved answers](bench/results/savant-low.json) are included.

### Other models

Share of the relevant text that survives when only the top 25% of lines are kept, averaged over the three tests:

```mermaid
xychart-beta horizontal
    title "Relevant text kept (%)"
    x-axis ["Granite 4.0 1B", "Qwen3 1.7B (used)", "Qwen3 0.6B", "Qwen3.5 2B", "Qwen2.5-Coder 1.5B", "Qwen3.5 0.8B", "Qwen2.5-Coder 0.5B", "Granite 4.0 350M", "Keyword search", "Start and end"]
    y-axis 0 --> 100
    bar [91, 90, 89, 87, 85, 82, 82, 79, 37, 16]
```

| Model | Find a function | Find one line | Find the error in a log | Median time | Peak GPU memory |
|---|---|---|---|---|---|
| [Granite 4.0 1B](bench/results/model-granite-1B.json) | 81% | 93% | 100% | 268 ms | 3.4 GB |
| [Qwen3 1.7B (used)](bench/results/model-1.7B.json) | 75% | 95% | 100% | 196 ms | 3.6 GB |
| [Qwen3 0.6B](bench/results/model-0.6B.json) | 76% | 90% | 100% | 153 ms | 1.7 GB |
| [Qwen3.5 2B](bench/results/model-3.5-2B.json) | 79% | 82% | 100% | 275 ms | 3.7 GB |
| [Qwen2.5-Coder 1.5B](bench/results/model-coder-1.5B.json) | 76% | 84% | 95% | 235 ms | 3.1 GB |
| [Qwen3.5 0.8B](bench/results/model-3.5-0.8B.json) | 68% | 79% | 100% | 243 ms | 2.0 GB |
| [Qwen2.5-Coder 0.5B](bench/results/model-coder-0.5B.json) | 62% | 85% | 100% | 129 ms | 1.1 GB |
| [Granite 4.0 350M](bench/results/model-granite-350M.json) | 71% | 75% | 91% | 113 ms | 0.9 GB |

Granite 4.0 1B does better on functions (29 samples better, 13 worse, 18 the same), ties on single lines and is about a third slower, so the plugin stays on Qwen3 1.7B. Timings come from more than one session on the same GPU. "Start and end" is a simple cut, not omp's own rules. Reproduce with, for example, `uv run calibrate.py granite-1B`; Qwen3.5 needs a modified scorer, as described above.

### omp with ranking on and off

**What ranking adds.** Spotlight trims tool output on both sides here. "Off" gets no ranking, so omp picks the lines by its own rules. Nothing goes to Stencil Cloud. 8 runs per side on 4 tasks:

| | Ranking on | Ranking off | Change |
|---|---|---|---|
| Fix passes the hidden tests | 8 of 8 | 8 of 8 | same |
| Total tokens | 1.89 M | 2.37 M | −20% |
| Tool output shown to the model | 223 k characters | 250 k characters | −11% |
| Model calls | 136 | 154 | −12% |
| Median time | 63 s | 64 s | same |
| Ranking calls failed | 0 of 31 | all 31, on purpose | |

**This does not show a saving.** A second batch of 8 runs without ranking used 1.71 M tokens, less than the 1.89 M with ranking. The same setup varied by 0.66 M tokens between batches, more than any difference measured here. A batch ranked by Granite 4.0 1B used 1.83 M. All of these runs fixed the bug. Raw numbers: [first batch](bench/results/2026-12-23-ranking-only.json), [repeat without ranking](bench/results/2026-12-23-no-ranking-repeat.json), [Granite](bench/results/2026-12-23-granite-1B.json).

**Against no Spotlight at all.** An earlier test compared trimming and local ranking together with Spotlight fully off, on the same tasks. omp used **18% fewer tokens** and fixed the same bugs:

| | On | Off | Change |
|---|---|---|---|
| Fix passes the hidden tests | 8 of 8 | 8 of 8 | same |
| Total tokens | 1.73 M | 2.11 M | −18% |
| Tool output shown to the model | 208 k characters | 296 k characters | −30% |
| Model calls | 125 | 132 | −5% |
| Median time | 64 s | 88 s | −27% |
| Ranking calls failed | 0 of 26 | none made | |

Total tokens for each pair:

| Task | On | Off | Change |
|---|---|---|---|
| Fuel units, run 1 | 250 k | 271 k | −8% |
| Fuel units, run 2 | 217 k | 260 k | −16% |
| Lap glitch, run 1 | 185 k | 226 k | −18% |
| Lap glitch, run 2 | 177 k | 234 k | −25% |
| Wheel lock-up, run 1 | 296 k | 448 k | −34% |
| Wheel lock-up, run 2 | 421 k | 383 k | +10% |
| Pit label, run 1 | 118 k | 115 k | +3% |
| Pit label, run 2 | 69 k | 171 k | −60% |

How far to trust this:

- **Token use varies a lot between identical runs.** The same task with ranking off differed by up to about 50%, so the real saving could be much larger or smaller than 18%.
- **Most tokens were cached input,** which is usually cheaper, so 18% fewer tokens does not mean an 18% lower bill.
- **Three runs hit the 4-minute limit** (one on, two off) after the fix was finished, because omp was still waiting for a command the agent had left running. Under the strict rule below that makes 7 of 8 solved with ranking on and 6 of 8 off, but it says nothing about ranking. In the 5 pairs without such a run, ranking on used 22% fewer tokens and the median time was 66 s against 81 s.
- **"On" is omp's trimming and local ranking together.** The first table separates them.
- **One model, one repository, small fixes.** Results may differ elsewhere.

[Raw numbers](bench/results/2026-12-23.json).

An earlier run is [kept but invalid](bench/results/2026-12-23-gpu-busy-invalid.json): a game was using the same GPU and all 27 ranking calls timed out. In that run "on" used 10% more tokens than "off", so check that ranking is really working before expecting a saving.

**Method**

- **Tasks:** four real bug fixes from [RaceIQ](https://github.com/SpeedHQ/RaceIQ), listed in [`bench/tasks.json`](bench/tasks.json). The agent gets the bug description and the code from just before the fix, without git history.
- **Scoring:** the tests from the original fix are added after the agent stops. They fail before the real fix and pass after it. A run that hits the 4-minute limit counts as unsolved.
- **Pairs:** each task runs with ranking on and off at the same time, two pairs at once.
- **Model:** `subq-savant-1.4-free` at low effort, with the same prompt and tools on both sides and no personal rules or skills. The model is a cloud model; only the ranking is local.
- **Other extensions:** none in the ranking test. The earlier test kept the machine's installed omp extensions on for both sides; one of them, TokenEconomizer, shortens some `bash` output before Spotlight sees it.
- **Settings:** omp normally skips ranking on a random share of outputs. Both shares are set to 0.
- **Validity checks:** the script refuses to start when ranking is slow, and marks a run invalid when more than 10% of rankings fail or an "off" run gets a ranking. `onoff.py` now runs the ranking test only.

Reproduce on Windows with a clone of RaceIQ and [Bun](https://bun.sh):

```sh
uv run bench/onoff.py prep path/to/RaceIQ path/to/workdir
uv run bench/onoff.py run path/to/RaceIQ path/to/workdir
```

## Tests

```sh
uv run test_server.py   # server behaviour with a stand-in model, no GPU needed
uv run smoke.py         # real model, needs the server running
```

## Limits

- **Sharing the GPU makes ranking slow.** A game or another model can push it past omp's 5-second limit, and omp then trims without ranking. The server also slows the other program, so while gaming use a [preferred server](#use-a-faster-machine-on-your-network) or turn it off, which switches to Stencil if Spotlight Experiment is on.
- **Macs are experimental.** The server and ranking ran on a small Apple Silicon test machine from GitHub, but about 3,000 tokens took 7.3 seconds there, which is past the same limit. Faster Macs have not been measured, and the plugin has not been tried inside omp on a Mac. If yours is too slow, use a [preferred server](#use-a-faster-machine-on-your-network) with an NVIDIA GPU.
- **Very long outputs** (around 70,000 tokens) take 6 to 7 seconds, which is also past that limit.
- **Ranking can miss.** In the function test it dropped about a quarter of the relevant lines.
- **The settings row uses an omp internal**, so an omp update could hide it or stop the plugin from loading.

## Licence

[MIT](LICENSE). Qwen3-1.7B-Base is downloaded separately under its own licence.
