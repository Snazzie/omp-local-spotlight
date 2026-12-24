# omp-local-spotlight-ranking

Private, local ranking of tool output for [omp](https://omp.sh).

omp can trim long tool output (files, logs, search results) down to the lines that matter before your model reads it. To choose those lines, it normally sends the output to Stencil Spotlight, a cloud service. This plugin does the ranking on your own GPU instead.

## Does it help?

- **It finds the right lines.** Keeping only the top 25% of lines, the default model keeps 91% of the relevant text on average, against 37% for keyword search ([ranking tests](#ranking-quality)).
- **Spotlight's trimming with this ranking used 25% fewer tokens than no Spotlight** in 20 omp runs per side, but one of the four bugs supplied all of that saving ([details](#tokens-and-model-calls-in-omp)).
- **Local ranking has not been shown to save tokens beyond trimming alone.** The difference was 9%, which is within the noise ([details](#tokens-and-model-calls-in-omp)).
- **A paid cloud ranker did better.** Jev 1.14 kept 97% of the relevant text and used 16% fewer tokens than trimming alone. It was tested only for comparison and is not an option in this plugin ([details](#compared-with-jev)).

The main reason to use it is privacy: tool output is ranked without going to a cloud service.

## Privacy

- **Ranking stays on your machine.** Tool output, your task and the command are sent only to `127.0.0.1`, and from there to another machine only if you set one.
- **No cloud fallback.** While local ranking is on and the local server is down, busy or slow, omp uses its own rules without ranking.
- **Off can mean Stencil.** Turning local ranking off returns omp to Stencil's cloud if omp's own **Spotlight Experiment** setting is on. The footer always shows which one is in use: `spotlight-ranking: local`, `stencil` or `off`.
- **Switching between local and Stencil needs an omp restart.** Changing the local model does not. omp fixes the ranking address when a session starts, so after a switch the open session ranks nothing.
- **Nothing is logged except sizes.** The server log holds line counts, token counts and timings, not content.

What this does not cover:

- Your main model still receives your prompts and the trimmed tool output. Use a local model as well if nothing may leave your machine.
- The first start downloads Python packages and the model you chose: [Granite 4.0 1B Base](https://huggingface.co/ibm-granite/granite-4.0-1b-base) or [Qwen3.5 0.8B Base](https://huggingface.co/Qwen/Qwen3.5-0.8B-Base). No tool output is sent. The model version is fixed, so later starts load it from disk without contacting Hugging Face.

## Requirements

- An NVIDIA GPU with about 4 GB of free memory (about 2.5 GB with the smaller [model](#choose-the-model)), or an Apple Silicon Mac with macOS 14 or later (experimental, see [Limits](#limits)). Intel Macs are not supported
- [uv](https://docs.astral.sh/uv/) and about 6 GB of downloads, or 4.5 GB with the smaller model. The plugin fetches the packages and the model on first start and shows the model download as a percentage in the omp status bar
- omp with a Stencil credential: omp refuses to rank without one, even for a local server

Developed and tested only on Windows 11 with an RTX 3080 Ti and omp 19.8.11.

## Install

### Let omp install it

Paste this into omp:

```text
Install the omp plugin from https://github.com/Snazzie/omp-local-spotlight-ranking for me.

1. Read the Requirements and Privacy sections of its README.
2. Check that this computer has an NVIDIA GPU with about 4 GB of free memory (nvidia-smi) or is an Apple Silicon Mac, and that it has about 10 GB of free disk space and uv. If the GPU or disk space is missing, stop and tell me. With 2.5 to 4 GB of free GPU memory, continue and tell me to choose the smaller model. If uv is missing, ask me before installing it from https://docs.astral.sh/uv/.
3. Run: omp plugin install github:Snazzie/omp-local-spotlight-ranking
4. Run: omp plugin doctor, and report any error for this plugin.

Do not turn the plugin on or change my other omp settings. When you are done, tell me to:
- restart omp, run /local-spotlight-ranking qwen3.5-0.8b first if I need the smaller model, then /local-spotlight-ranking on, which downloads up to 6 GB the first time
- wait until the footer shows "spotlight-ranking: local", and restart omp once more if it says "from next session"
- check that I am signed in to Stencil in omp, because omp does not rank without it
```

### Install it yourself

```sh
omp plugin install github:Snazzie/omp-local-spotlight-ranking
```

**Updating from v0.3.2 or earlier:** the setting is now `local-spotlight-ranking.enabled`, so turn it on again. Until you do, omp ranks with Stencil Cloud if Spotlight Experiment is on. The default model has also changed, which is another 3.3 GB download.

Start a new omp session, then turn on **Local Spotlight Ranking** at the top of `/settings` → **Tools**, or run:

```
/local-spotlight-ranking on
/local-spotlight-ranking off
/local-spotlight-ranking status
```

### Choose the model

Pick one under **Local Spotlight Ranking: Model** in `/settings` → **Tools**, or run `/local-spotlight-ranking granite-4.0-1b` or `/local-spotlight-ranking qwen3.5-0.8b`.

| | Granite 4.0 1B (default) | Qwen3.5 0.8B |
|---|---|---|
| Finds a function | 81% | 68% |
| Finds one line | 93% | 79% |
| Finds the error in a log | 100% | 100% |
| Median time | 268 ms | 243 ms |
| Download | 3.3 GB | 1.7 GB |
| GPU memory | 3.4 GB | 2.0 GB |

Take Granite unless GPU memory is tight: it finds more of the relevant lines. That has not been shown to change how many tokens omp uses or how many bugs it fixes, see [the benchmarks](#tokens-and-model-calls-in-omp). Changing the model restarts the server, and all sessions share the one chosen last.

All sessions share one server. It starts when needed and exits after 30 minutes without a request.

### Use a faster machine on your network

On that machine, clone this repository and run:

```sh
uv run server.py --host 0.0.0.0
```

Add `--model qwen3.5-0.8b` to use the smaller model there. That machine's own choice applies while it answers.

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

The server reads the output with the first 33 of 40 layers of Granite 4.0 1B (or 16 of 24 of Qwen3.5 0.8B), followed by the question omp is asking. It generates no text. Four attention heads (one for Qwen) show which lines the model looks back at, and those lines score highest. `calibrate.py` picked the heads on separate samples.

## Benchmarks

### Ranking quality

How much of the relevant text survives when only the top 25% of lines are kept, on 161 held-out samples, with the default model:

| Method | Find a function | Find one line | Find the error in a log |
|---|---|---|---|
| **Local ranking (Granite 4.0 1B)** | **81%** | **93%** | **100%** |
| Keyword search (BM25) | 45% | 53% | 13% |
| Keep start and end | 15% | 23% | 10% |

Median 268 ms, slowest 475 ms, peak GPU memory 3.4 GB, on an RTX 3080 Ti.

**Method.** Function and single-line samples are 300-line windows of Python standard library code. The question is the function's docstring or a line's comment, which is removed from the text. Log samples are generated noise with a real-looking error planted inside. The heads were chosen on different modules and different errors from the ones tested. Python's standard library is probably in the model's training data, and the logs are synthetic, so expect lower scores on your own code.

Reproduce with `uv run calibrate.py`. This also rewrites `heads-granite-4.0-1b.json`.

**Compared with a cloud chat model.** On the same samples, asking `subq-savant-1.4-free` at low effort to pick the lines scored 90% (function), 84% (one line) and 100% (log). It took a median of 3.4 s and up to 47.9 s, against omp's 5-second limit. `eval_chat.py` runs this comparison and sends the samples to OpenCode; its [saved answers](bench/results/savant-low.json) are included.

### All models tested

The plugin offers two of these: Granite 4.0 1B (the default) and Qwen3.5 0.8B. The rest were only tested. Jev 1.14 is a paid cloud service, used only for comparison and not an option in the plugin.

In all three charts, no Spotlight is the zero point: it loses no text, adds no time and cuts nothing.

![Relevant text lost by each model against no Spotlight when 75% of lines are cut](bench/charts/quality-vs-no-spotlight.svg)

![Time each model adds per tool output against no Spotlight](bench/charts/speed-vs-no-spotlight.svg)

![Text cut and time added by each model against no Spotlight](bench/charts/speed-saving-vs-no-spotlight.svg)

The time is for ranking only, not a whole omp task. The last chart shows how much tool output each model could cut on the test samples, not [tokens saved in omp](#tokens-and-model-calls-in-omp). Granite 4.0 1B, Qwen3 1.7B and Qwen3 0.6B are too close to separate: resampling the tests gives 66–80%, 61–75% and 55–75%.

| Model | Find a function | Find one line | Find the error in a log | Median time | Peak GPU memory | Ranking cost |
|---|---|---|---|---|---|---|
| [Jev 1.14](bench/results/model-jev-1.14.json) | 95% | 95% | 100% | 381 ms | none | [Paid](#what-ranking-costs) |
| [Granite 4.0 1B (default)](bench/results/model-granite-1B.json) | 81% | 93% | 100% | 268 ms | 3.4 GB | Free |
| [Qwen3 1.7B](bench/results/model-1.7B.json) | 75% | 95% | 100% | 196 ms | 3.6 GB | Free |
| [Qwen3 0.6B](bench/results/model-0.6B.json) | 76% | 90% | 100% | 153 ms | 1.7 GB | Free |
| [Qwen3.5 2B](bench/results/model-3.5-2B.json) | 79% | 82% | 100% | 275 ms | 3.7 GB | Free |
| [Qwen2.5-Coder 1.5B](bench/results/model-coder-1.5B.json) | 76% | 84% | 95% | 235 ms | 3.1 GB | Free |
| [Qwen3.5 0.8B (option)](bench/results/model-3.5-0.8B.json) | 68% | 79% | 100% | 243 ms | 2.0 GB | Free |
| [Qwen2.5-Coder 0.5B](bench/results/model-coder-0.5B.json) | 62% | 85% | 100% | 129 ms | 1.1 GB | Free |
| [Granite 4.0 350M](bench/results/model-granite-350M.json) | 71% | 75% | 91% | 113 ms | 0.9 GB | Free |
| [SWE-Pruner](bench/results/model-swe-pruner.json) | 92% | 66% | 73% | 172 ms | 5.3 GB | Free |
| [jina-reranker-v3](bench/results/model-jina-v3.json) | 61% | 75% | 79% | 337 ms | 1.5 GB | Free |
| [OpenProvence xsmall](bench/results/model-open-provence.json) | 83% | 74% | 43% | 38 ms | 2.4 GB | Free |

Against Qwen3 1.7B, which the plugin used up to v0.3.2, Granite 4.0 1B keeps more of the functions (29 samples better, 13 worse, 18 the same), ties on single lines and takes about a third longer. Overall the two are close.

"Start and end" is a simple cut, not omp's own rules. Timings come from more than one session on the same GPU. Redraw the charts with `uv run bench/charts.py`. The log test is too easy to separate the better models. Heads were chosen the same way for each Granite and Qwen model. Reproduce with, for example, `uv run calibrate.py 1.7B`.

**Qwen3.5.** The times of both sizes are not their best, because the optional `flash-linear-attention` and `causal_conv1d` libraries were not installed. Only one in four of their layers has the full attention that ranking needs, which probably explains their lower scores.

### Compared with other local rerankers

[SWE-Pruner](https://huggingface.co/ayanami-kitasan/code-pruner), [OpenProvence xsmall](https://huggingface.co/hotchpotch/open-provence-reranker-xsmall-v1) and [jina-reranker-v3](https://huggingface.co/jinaai/jina-reranker-v3) are published models made for ranking or trimming text. Inside omp, [none of them did better than Granite](#tokens-and-model-calls-in-omp). In the ranking test, on the same 161 samples:

| | Granite 4.0 1B (default) | SWE-Pruner | jina-reranker-v3 | OpenProvence xsmall |
|---|---|---|---|---|
| Relevant text kept in the top 25% of lines | **91%** | 77% | 72% | 67% |
| Text that can be cut while 90% of the relevant lines survive | **73%** | 34% | 39% | 28.5% |
| Median time | 268 ms | 172 ms | 337 ms | **38 ms** |
| Slowest | 475 ms | 9,431 ms | 509 ms | **359 ms** |
| Peak GPU memory | 3.4 GB | 5.3 GB | **1.5 GB** | 2.4 GB |
| Licence | Apache 2.0 | MIT | CC BY-NC 4.0 (no commercial use) | MIT |

Granite did best overall, but SWE-Pruner, which is made for code, found more of the functions (92% against 81%). It was much weaker on single lines and logs.

The comparison favours Granite. Its attention heads were chosen on the same three kinds of sample, from different files, while these three were used as published. Each got the same question as Granite. SWE-Pruner ran without its padding to 8,192 tokens, which the model masks out anyway. jina-reranker-v3 got one line per document, 64 at a time. OpenProvence got one line per sentence. SWE-Pruner's slowest time came when the GPU, shared with other programs, had run out of free memory.

They need their own packages, so reproduce with `uv run --script eval_rerankers.py swe-pruner`, `jina-v3` or `open-provence`. This keeps them out of the plugin's environment. It runs the models' own code, fixed to the versions that were reviewed.

### Compared with Jev

[Jev](https://docs.typesafe.ai/) is a paid cloud model from TypeSafe that answers typed questions about a text. It was asked whether each line is one of the most important for the goal, all lines in one request, through OpenCode Go. Tool output leaves your machine when it is used this way, so the plugin does not offer it.

On the same 161 samples:

| | Jev 1.14 | Granite 4.0 1B (default) |
|---|---|---|
| Relevant text kept in the top 25% of lines | **97%** | 91% |
| Text that can be cut while 90% of the relevant lines survive | **85.5%** | 73% |
| Median time | 381 ms | **268 ms** |
| Slowest | 3,378 ms | **475 ms** |

The difference is in finding functions (95% against 81%). Jev's times include the network. Reproduce with `uv run eval_jev.py jev-1.14`, which reuses the [saved answers](bench/results/jev-1.14.json).

### What ranking costs

| | 161-sample test | 20 omp runs (66 rankings) | Per 1,000 outputs, test | Per 1,000 outputs, omp |
|---|---|---|---|---|
| Jev 1.14, OpenCode Go allowance used | $0.39 | $0.11 | $2.45 | $1.58 |
| Jev 1.14, list price | $0.07 | $0.02 | $0.41 | $0.26 |
| Granite 4.0 1B, the other Granite and Qwen models, SWE-Pruner, OpenProvence and jina-reranker-v3 | Free | Free | Free | Free |

The list price is $0.042 per million input tokens, and the test used 1.56 million. OpenCode Go took six times the list price from the allowance. Tokens were not saved for the omp runs, so their list price is the recorded allowance divided by six. The omp totals include three warm-up requests; the cost per 1,000 does not.

The coding model in the omp runs, `subq-savant-1.4-free`, was free, so the tokens saved there did not save any money in these tests.

### Tokens and model calls in omp

Does Spotlight make omp use fewer tokens or model calls? The baseline is Spotlight fully off: no trimming and no ranking. "Trimming, no ranking" means omp picks the lines by its own rules. The other rows trim with a model choosing the lines. Each row is 20 runs: 4 bugs, 5 times each. Nothing goes to Stencil Cloud. In the Jev row, tool output goes to OpenCode for ranking.

![Change in total tokens for each setup against no Spotlight, with likely ranges](bench/charts/tokens-vs-no-spotlight.svg)

![Change in model calls for each setup against no Spotlight, with likely ranges](bench/charts/calls-vs-no-spotlight.svg)

| | Total tokens | Change | Likely range | Model calls | Change | Likely range | Bugs fixed |
|---|---|---|---|---|---|---|---|
| No Spotlight | 6.40 M |  |  | 371 |  |  | 18 of 20 |
| Jev 1.14 | 4.42 M | −31% | −41% to −17% | 319 | −14% | −23% to −1% | 20 of 20 |
| Qwen3.5 0.8B (option) | 4.55 M | −29% | −40% to −15% | 327 | −12% | −21% to +1% | 19 of 20 |
| Granite 4.0 1B (default) | 4.78 M | −25% | −36% to −10% | 323 | −13% | −23% to 0% | 20 of 20 |
| Qwen2.5-Coder 0.5B | 5.11 M | −20% | −35% to 0% | 340 | −8% | −20% to +7% | 20 of 20 |
| Qwen3 0.6B | 5.14 M | −20% | −31% to −3% | 356 | −4% | −16% to +11% | 20 of 20 |
| Qwen3 1.7B | 5.14 M | −20% | −33% to −1% | 346 | −7% | −18% to +8% | 20 of 20 |
| jina-reranker-v3 | 5.17 M | −19% | −29% to −5% | 348 | −6% | −16% to +7% | 20 of 20 |
| Trimming, no ranking | 5.27 M | −18% | −30% to 0% | 354 | −5% | −16% to +11% | 20 of 20 |
| Qwen3.5 2B | 5.43 M | −15% | −30% to +4% | 369 | −1% | −14% to +16% | 20 of 20 |
| SWE-Pruner | 6.02 M | −6% | −21% to +14% | 382 | +3% | −10% to +19% | 20 of 20 |

Likely ranges are 95%, from resampling the runs of each bug.

**Over all four bugs, trimming gives most of the saving.** It cut tokens by 18% without any ranking.

**One bug supplies all of it.** Without Spotlight, four of the five lap glitch runs used 592 k to 733 k tokens, against 245 k to 343 k with trimming. Without that bug, trimming alone changes tokens by +13% (likely range −7% to +35%) and trimming with Granite by −3% (−17% to +14%). So Spotlight can prevent a very expensive run, but these tests do not show a saving on typical ones. The no-Spotlight runs were also made last, on their own, so changes in the cloud model's behaviour could affect them.

**Local ranking has not been shown to save tokens beyond trimming alone.** Against trimming without ranking, Granite 4.0 1B used 9% fewer tokens (likely range −21% to +5%) and Qwen3.5 0.8B 14% fewer (−26% to +1%). Every local model's range includes zero, for tokens and for calls. Better ranking did not mean fewer calls either: Qwen3.5 0.8B ranks worse than Qwen3 1.7B on the test samples, yet made fewer.

**The published rerankers did not help.** Against trimming alone, SWE-Pruner used 14% more tokens (likely range −3% to +34%) and jina-reranker-v3 2% fewer (−13% to +12%). Against Granite, SWE-Pruner used 26% more (+8% to +46%) and jina-reranker-v3 8% more (−3% to +21%).

**OpenProvence is incomplete.** OpenCode retired the coding model during its runs, which spoiled 6 of the 20. The 14 good runs fixed every bug, with 9% more tokens per bug than trimming alone (−12% to +33%). It is not in the table or charts. [Its good runs](bench/results/omp-runs-open-provence-incomplete.json) are saved.

**Jev is the only ranker with a clear saving over trimming alone.** It used 16% fewer tokens (likely range −28% to −2%), and 18% fewer without the lap glitch bug (−30% to −3%). Its 10% fewer calls are within the noise (−19% to +1%). Against Granite, its 7.5% fewer tokens are too (−20% to +7%), so these runs do not show that Jev beats Granite in omp. With nine rankers tested, one clear result could also be luck. One of its 66 rankings took 7.5 seconds, past omp's 5-second limit, and that output was trimmed without ranking.

**Runs vary a lot.** The same bug and setup can take more than twice as many tokens from one run to the next, because the coding model does not take the same steps each time. In two earlier batches of 8 runs with trimming and no ranking, totals were [2.37 M](bench/results/2026-12-23-ranking-only.json) and [1.71 M](bench/results/2026-12-23-no-ranking-repeat.json) tokens.

"Trimming, no ranking" and Granite ran side by side; the other models ran afterwards, one at a time. Qwen2.5-Coder 1.5B and Granite 4.0 350M were not run in omp. [Raw numbers](bench/results/omp-runs.json).

### How the omp runs were made

- **Tasks:** four real bug fixes from [RaceIQ](https://github.com/SpeedHQ/RaceIQ), listed in [`bench/tasks.json`](bench/tasks.json). The agent gets the bug description and the code from just before the fix, without git history.
- **Scoring:** the tests from the original fix are added after the agent stops. They fail before the real fix and pass after it. "Bugs fixed" counts runs whose fix passes, even when omp was stopped at the 4-minute limit (10 runs were, 9 of them already fixed).
- **Load:** four omp runs at a time.
- **Model:** `subq-savant-1.4-free` at low effort, with the same prompt and tools on both sides and no personal rules or skills. The model is a cloud model; only the ranking is local, except in the Jev row.
- **The model is gone:** OpenCode retired it on 23 December 2026, so these runs cannot be repeated exactly. Use `--model` to pick another, and compare only runs made with the same one.
- **Other extensions:** none.
- **Settings:** omp normally skips ranking on a random share of outputs. Both shares are set to 0.
- **Validity checks:** the script refuses to start when ranking is slow, and marks a run invalid when more than 10% of rankings fail or a "no ranking" run (called "off" in the script) gets one.

The script covers the no-ranking and Granite rows. Jev and the published rerankers used small adapters in front of the same script, which are not included. The rerankers got only the goal, not the task and earlier commands that Granite and Jev also get. For Jev, the [ranking times and costs](bench/results/jev-1.14-omp-rankings.json) are saved. Run the script on Windows with a clone of RaceIQ and [Bun](https://bun.sh):

```sh
uv run bench/onoff.py prep path/to/RaceIQ path/to/workdir --reps 5
uv run bench/onoff.py run path/to/RaceIQ path/to/workdir --reps 5 --minutes 45
```

## Tests

```sh
uv run test_server.py   # server behaviour with a stand-in model, no GPU needed
uv run smoke.py         # real model, needs the server running
```

## Limits

- **Sharing the GPU makes ranking slow.** A game or another model can push it past omp's 5-second limit, and omp then trims without ranking. The server also slows the other program, so while gaming use a [preferred server](#use-a-faster-machine-on-your-network) or turn it off, which switches to Stencil if Spotlight Experiment is on.
- **Macs are experimental.** The server and ranking ran on a small Apple Silicon test machine from GitHub, but about 3,000 tokens took 7.3 seconds there with the earlier Qwen3 1.7B, which is past the same limit. Granite has not been measured on a Mac and is slower than that model on an NVIDIA GPU. Faster Macs have not been measured, and the plugin has not been tried inside omp on a Mac. If yours is too slow, use a [preferred server](#use-a-faster-machine-on-your-network) with an NVIDIA GPU.
- **Very long outputs** are right at that limit: 3,000 log lines took 4.8 seconds with Granite and 5.1 with Qwen3.5 0.8B. The server gives up on an output once it is clearly going to miss the limit, so other sessions are not held up, and omp trims that output without ranking.
- **All sessions share one server**, which ranks one output at a time. A request that has waited 4 seconds is dropped, and omp trims that output without ranking.
- **Ranking can miss.** In the function test Granite dropped about a fifth of the relevant lines and Qwen3.5 0.8B about a third.
- **The settings rows use an omp internal**, so an omp update could hide them or stop the plugin from loading.

## Licence

[MIT](LICENSE). The models are downloaded separately under their own licences.
