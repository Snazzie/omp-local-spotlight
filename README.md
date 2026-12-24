# omp-local-spotlight-ranking

Private, local ranking of tool output for [omp](https://omp.sh).

omp can trim long tool output (files, logs, search results) down to the lines that matter before your model reads it. To choose those lines, it normally sends the output to Stencil Spotlight, a cloud service. This plugin does the ranking on your own GPU instead.

## Does it help?

- **It finds the right lines.** Keeping only the top 25% of lines, the default model keeps 90% of the relevant text on average, against 37% for keyword search ([ranking tests](#ranking-quality)).
- **Trimming gives the model fewer new tokens, but more steps.** In 260 omp runs with DeepSeek V4.1 Flash, trimming without ranking used 22% fewer new tokens than no Spotlight, but made 24% more model calls and re-read more cached context ([details](#tokens-and-model-calls-in-omp)).
- **The default model, Qwen3 1.7B, had one of the two largest savings:** 34% fewer new tokens than no Spotlight (likely range 21% to 45%), with 19% more model calls. Its lead over trimming alone is small enough to be luck.
- **Jev, a cloud ranker, finds more of the right lines.** Jev 1.16 kept 98% of the relevant text. You can [choose it](#rank-with-a-cloud-model), but it is not private ([details](#compared-with-jev)).

Use it for privacy if you want Spotlight: tool output is ranked without going to a cloud service.

## Privacy

This describes the local models. Choosing a [cloud model](#rank-with-a-cloud-model), such as Jev, sends tool output, your task, recent commands and the agent's last message to its provider.

- **Ranking stays on your machine.** Tool output, your task and the command are sent only to `127.0.0.1`, and from there to another machine only if you set one.
- **No cloud fallback.** While local ranking is on and the local server is down, busy or slow, omp uses its own rules without ranking.
- **Off can mean Stencil.** Turning local ranking off returns omp to Stencil's cloud if omp's own **Spotlight Experiment** setting is on. The footer always shows which one is in use: `spotlight-ranking: local`, `cloud`, `stencil` or `off`.
- **Switching between local, cloud and Stencil needs an omp restart.** Changing from one local model to another does not. omp fixes the ranking address when a session starts, so after a switch the open session ranks nothing.
- **Nothing is logged except sizes.** The server log holds line counts, token counts and timings, not content.

What this does not cover:

- Your main model still receives your prompts and the trimmed tool output. Use a local model as well if nothing may leave your machine.
- The first start downloads Python packages and the model you chose: [Qwen3 1.7B Base](https://huggingface.co/Qwen/Qwen3-1.7B-Base), [Granite 4.0 1B Base](https://huggingface.co/ibm-granite/granite-4.0-1b-base) or [Qwen3.5 0.8B Base](https://huggingface.co/Qwen/Qwen3.5-0.8B-Base). No tool output is sent. The model version is fixed, so later starts load it from disk without contacting Hugging Face.

## Requirements

- An NVIDIA GPU with about 4 GB of free memory (about 2.5 GB with the smallest [model](#choose-the-model)), or an Apple Silicon Mac with macOS 14 or later (experimental, see [Limits](#limits)). Intel Macs are not supported
- [uv](https://docs.astral.sh/uv/) and about 6 GB of downloads, or 4.5 GB with the smallest model. The plugin fetches the packages and the model on first start and shows the model download as a percentage in the omp status bar
- omp with a Stencil credential: omp refuses to rank without one, even for a local server

Developed and tested only on Windows 11 with an RTX 3080 Ti and omp 19.8.11.

## Install

### Let omp install it

Paste this into omp:

```text
Install the omp plugin from https://github.com/Snazzie/omp-local-spotlight-ranking for me.

1. Read the Requirements and Privacy sections of its README.
2. Check that this computer has an NVIDIA GPU with about 4 GB of free memory (nvidia-smi) or is an Apple Silicon Mac, and that it has about 10 GB of free disk space and uv. If the GPU or disk space is missing, stop and tell me. With 2.5 to 4 GB of free GPU memory, continue and tell me to choose the smallest model. If uv is missing, ask me before installing it from https://docs.astral.sh/uv/.
3. Run: omp plugin install github:Snazzie/omp-local-spotlight-ranking
4. Run: omp plugin doctor, and report any error for this plugin.

Do not turn the plugin on or change my other omp settings. When you are done, tell me to:
- restart omp, run /local-spotlight-ranking qwen3.5-0.8b first if I need the smallest model, then /local-spotlight-ranking on, which downloads up to 6 GB the first time
- wait until the footer shows "spotlight-ranking: local", and restart omp once more if it says "from next session"
- check that I am signed in to Stencil in omp, because omp does not rank without it
```

### Install it yourself

```sh
omp plugin install github:Snazzie/omp-local-spotlight-ranking
```

**Updating from v0.3.2 or earlier:** the setting is now `local-spotlight-ranking.enabled`, so turn it on again. Until you do, omp ranks with Stencil Cloud if Spotlight Experiment is on.

**Updating from v0.4 or v0.5.0:** the default model is now Qwen3 1.7B, a 3.4 GB download if you do not have it. To keep Granite, run `/local-spotlight-ranking granite-4.0-1b`.

Start a new omp session, then turn on **Local Spotlight Ranking** at the top of `/settings` → **Tools**, or run:

```
/local-spotlight-ranking on
/local-spotlight-ranking off
/local-spotlight-ranking status
```

### Choose the model

Pick one under **Local Spotlight Ranking: Model** in `/settings` → **Tools**, or run `/local-spotlight-ranking qwen3-1.7b`, `/local-spotlight-ranking granite-4.0-1b` or `/local-spotlight-ranking qwen3.5-0.8b`.

| | Qwen3 1.7B (default) | Granite 4.0 1B | Qwen3.5 0.8B |
|---|---|---|---|
| Finds a function | 75% | 81% | 68% |
| Finds one line | 95% | 93% | 79% |
| Finds the error in a log | 100% | 100% | 100% |
| New tokens in omp against no Spotlight | −34% | −7% | −14% |
| Median time | 196 ms | 268 ms | 243 ms |
| Download | 3.4 GB | 3.3 GB | 1.7 GB |
| GPU memory | 3.6 GB | 3.4 GB | 2.0 GB |

Take Qwen3 1.7B unless GPU memory is tight. It finds about as much as Granite, ranks typical outputs faster, and used fewer new tokens in [the omp benchmark](#tokens-and-model-calls-in-omp). Granite is faster on very long, number-heavy logs, which Qwen3 splits into more tokens. Every model fixed all the bugs. Changing the model restarts the server, and all sessions share the one chosen last.

All sessions share one server. It starts when needed and exits after 30 minutes without a request.

### Rank with a cloud model

System One models, such as Jev, answer typed questions instead of writing text. They need no GPU, but they are not private.

1. Sign in to a provider that offers one, such as OpenCode Go, in omp with `/login`.
2. Choose the model in `/settings` → **Tools** → **Local Spotlight Ranking: Model**, or run for example `/local-spotlight-ranking opencode-go/jev-1.16`. Then run `/local-spotlight-ranking on`.
3. Restart omp.

The list is not fixed: it shows every model omp finds at the providers you are signed in to that takes a System One request, such as `opencode-go/jev-1.13-free` or the decision models on OpenRouter. `omp models --kind judge` lists them too, along with a few that use other request formats and are not offered here. Only Jev 1.16 and 1.14 were [measured](#compared-with-jev). Others may rank badly, or refuse 300 questions in one request.

The free Jev has a small usage limit: about 500,000 tokens, or 50 rankings of 300 lines, used it up in testing, and it was still blocked three hours later. While blocked, omp trims without ranking.

The plugin runs a small server on `127.0.0.1:8792` that passes requests on to the provider. Local models use a different port, so sessions set to a local model never reach it. All sessions using a cloud model share this server and the model chosen last. When the provider is slow or fails, omp uses its own rules without ranking. The preferred server setting does not apply. The first start still installs the plugin's Python packages, but downloads no model.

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

The server reads the output with the first 21 of 28 layers of Qwen3 1.7B (33 of 40 for Granite 4.0 1B, 16 of 24 for Qwen3.5 0.8B), followed by the question omp is asking. It generates no text. Four attention heads (one for Qwen3.5) show which lines the model looks back at, and those lines score highest. `calibrate.py` picked the heads on separate samples.

## Benchmarks

### Ranking quality

How much of the relevant text survives when only the top 25% of lines are kept, on 161 held-out samples, with the default model:

| Method | Find a function | Find one line | Find the error in a log |
|---|---|---|---|
| **Local ranking (Qwen3 1.7B)** | **75%** | **95%** | **100%** |
| Keyword search (BM25) | 45% | 53% | 13% |
| Keep start and end | 15% | 23% | 10% |

Median 196 ms, slowest 444 ms, peak GPU memory 3.6 GB, on an RTX 3080 Ti.

**Method.** Function and single-line samples are 300-line windows of Python standard library code. The question is the function's docstring or a line's comment, which is removed from the text. Log samples are generated noise with a real-looking error planted inside. The heads were chosen on different modules and different errors from the ones tested. Python's standard library is probably in the model's training data, and the logs are synthetic, so expect lower scores on your own code.

Reproduce with `uv run calibrate.py`. This also rewrites `heads-qwen3-1.7b.json`.

**Compared with a cloud chat model.** On the same samples, asking `subq-savant-1.4-free` at low effort to pick the lines scored 90% (function), 84% (one line) and 100% (log). It took a median of 3.4 s and up to 47.9 s, against omp's 5-second limit. `eval_chat.py` runs this comparison and sends the samples to OpenCode; its [saved answers](bench/results/savant-low.json) are included.

### All models tested

The plugin offers three of these: Qwen3 1.7B (the default), Granite 4.0 1B and Qwen3.5 0.8B. Cloud models such as Jev come from [your providers](#rank-with-a-cloud-model). The rest were only tested.

In all three charts, no Spotlight is the zero point: it loses no text, adds no time and cuts nothing.

![Relevant text lost by each model against no Spotlight when 75% of lines are cut](bench/charts/quality-vs-no-spotlight.svg)

![Time each model adds per tool output against no Spotlight](bench/charts/speed-vs-no-spotlight.svg)

![Text cut and time added by each model against no Spotlight](bench/charts/speed-saving-vs-no-spotlight.svg)

The time is for ranking only, not a whole omp task. The last chart shows how much tool output each model could cut on the test samples, not [tokens saved in omp](#tokens-and-model-calls-in-omp). Granite 4.0 1B, Qwen3 1.7B and Qwen3 0.6B are too close to separate: resampling the tests gives 66–80%, 61–75% and 55–75%.

| Model | Find a function | Find one line | Find the error in a log | Median time | Peak GPU memory |
|---|---|---|---|---|---|
| [Jev 1.16](bench/results/model-jev-1.16.json) | 95% | 98% | 100% | 425 ms | none |
| [Jev 1.14](bench/results/model-jev-1.14.json) | 95% | 95% | 100% | 381 ms | none |
| [Granite 4.0 1B (option)](bench/results/model-granite-1B.json) | 81% | 93% | 100% | 268 ms | 3.4 GB |
| [Qwen3 1.7B (default)](bench/results/model-1.7B.json) | 75% | 95% | 100% | 196 ms | 3.6 GB |
| [Qwen3 0.6B](bench/results/model-0.6B.json) | 76% | 90% | 100% | 153 ms | 1.7 GB |
| [Qwen3.5 2B](bench/results/model-3.5-2B.json) | 79% | 82% | 100% | 275 ms | 3.7 GB |
| [Qwen2.5-Coder 1.5B](bench/results/model-coder-1.5B.json) | 76% | 84% | 95% | 235 ms | 3.1 GB |
| [Qwen3.5 0.8B (option)](bench/results/model-3.5-0.8B.json) | 68% | 79% | 100% | 243 ms | 2.0 GB |
| [Qwen2.5-Coder 0.5B](bench/results/model-coder-0.5B.json) | 62% | 85% | 100% | 129 ms | 1.1 GB |
| [Granite 4.0 350M](bench/results/model-granite-350M.json) | 71% | 75% | 91% | 113 ms | 0.9 GB |
| [SWE-Pruner](bench/results/model-swe-pruner.json) | 92% | 66% | 73% | 172 ms | 5.3 GB |
| [jina-reranker-v3](bench/results/model-jina-v3.json) | 61% | 75% | 79% | 337 ms | 1.5 GB |
| [OpenProvence xsmall](bench/results/model-open-provence.json) | 83% | 74% | 43% | 38 ms | 2.4 GB |

Against Qwen3 1.7B, Granite 4.0 1B, the default in v0.4 and v0.5.0, keeps more of the functions (29 samples better, 13 worse, 18 the same), ties on single lines and takes about a third longer. Overall the two are close.

"Start and end" is a simple cut, not omp's own rules. Timings come from more than one session on the same GPU. Redraw the charts with `uv run bench/charts.py`. The log test is too easy to separate the better models. Heads were chosen the same way for each Granite and Qwen model. Reproduce with, for example, `uv run calibrate.py granite-1B`.

**Qwen3.5.** The times of both sizes are not their best, because the optional `flash-linear-attention` and `causal_conv1d` libraries were not installed. Only one in four of their layers has the full attention that ranking needs, which probably explains their lower scores.

### Compared with other local rerankers

[SWE-Pruner](https://huggingface.co/ayanami-kitasan/code-pruner), [OpenProvence xsmall](https://huggingface.co/hotchpotch/open-provence-reranker-xsmall-v1) and [jina-reranker-v3](https://huggingface.co/jinaai/jina-reranker-v3) are published models made for ranking or trimming text. Inside omp, [none of them was clearly better than Qwen3 1.7B](#tokens-and-model-calls-in-omp). In the ranking test, on the same 161 samples:

| | Qwen3 1.7B (default) | SWE-Pruner | jina-reranker-v3 | OpenProvence xsmall |
|---|---|---|---|---|
| Relevant text kept in the top 25% of lines | **90%** | 77% | 72% | 67% |
| Text that can be cut while 90% of the relevant lines survive | **69%** | 34% | 39% | 28.5% |
| Median time | 196 ms | 172 ms | 337 ms | **38 ms** |
| Slowest | 444 ms | 9,431 ms | 509 ms | **359 ms** |
| Peak GPU memory | 3.6 GB | 5.3 GB | **1.5 GB** | 2.4 GB |
| Licence | Apache 2.0 | MIT | CC BY-NC 4.0 (no commercial use) | MIT |

Qwen3 1.7B did best overall, but SWE-Pruner, which is made for code, and OpenProvence found more of the functions (92% and 83% against 75%). Both were much weaker on single lines and logs.

The comparison favours Qwen3 1.7B. Its attention heads were chosen on the same three kinds of sample, from different files, while these three were used as published. Each got the same question as Qwen3 1.7B. SWE-Pruner ran without its padding to 8,192 tokens, which the model masks out anyway. jina-reranker-v3 got one line per document, 64 at a time. OpenProvence got one line per sentence. SWE-Pruner's slowest time came when the GPU, shared with other programs, had run out of free memory.

They need their own packages, so reproduce with `uv run --script eval_rerankers.py swe-pruner`, `jina-v3` or `open-provence`. This keeps them out of the plugin's environment. It runs the models' own code, fixed to the versions that were reviewed.

### Compared with Jev

[Jev](https://docs.typesafe.ai/) is a cloud model from TypeSafe that answers typed questions about a text. It was asked whether each line is one of the most important for the goal, all lines in one request, through OpenCode Go. Tool output leaves your machine when it is used this way, so the plugin uses it only if you [choose it](#rank-with-a-cloud-model).

On the same 161 samples:

| | Jev 1.16 | Jev 1.14 | Granite 4.0 1B (default) |
|---|---|---|---|
| Relevant text kept in the top 25% of lines | **98%** | 97% | 91% |
| Text that can be cut while 90% of the relevant lines survive | **91%** | 85.5% | 73% |
| Median time | 425 ms | 381 ms | **268 ms** |
| Slowest | 1,903 ms | 3,378 ms | **475 ms** |

The main difference from Granite is in finding functions (95% against 81%). Jev's times include the network. Reproduce with `uv run eval_jev.py jev-1.16`, which reuses the saved answers ([1.16](bench/results/jev-1.16.json), [1.14](bench/results/jev-1.14.json)). The script takes any System One model OpenCode offers.

Jev 1.13 Free is not scored: its usage limit stopped the test after 38 of the 161 samples.

### Tokens and model calls in omp

Does Spotlight make omp use fewer tokens or model calls? It sends fewer new tokens, but makes more calls. The baseline is Spotlight fully off: no trimming and no ranking. "Trimming, no ranking" means omp picks the lines by its own rules. The other rows trim with a model choosing the lines. Each row is 20 runs: 4 bugs, 5 times each. Nothing goes to Stencil Cloud. In the Jev rows, tool output goes to OpenCode for ranking.

New tokens are input the provider had not cached, plus output. Cache re-reads are the rest of the conversation, which every model call sends again. They are 86% to 92% of all tokens, so a plain total mostly shows the number of calls and the length of the conversation.

![Change in new tokens for each setup against no Spotlight, with likely ranges](bench/charts/new-tokens-vs-no-spotlight.svg)

![Change in cache re-reads for each setup against no Spotlight, with likely ranges](bench/charts/cache-reads-vs-no-spotlight.svg)

![Change in model calls for each setup against no Spotlight, with likely ranges](bench/charts/calls-vs-no-spotlight.svg)

| | New tokens | Change (likely range) | Cache re-reads | Change (likely range) | Model calls | Change (likely range) | Bugs fixed |
|---|---|---|---|---|---|---|---|
| No Spotlight | 506 k |  | 3.00 M |  | 221 |  | 20 of 20 |
| Jev 1.14 | 333 k | −34% (−46% to −21%) | 3.26 M | +9% (−10% to +30%) | 261 | +18% (+4% to +34%) | 20 of 20 |
| Qwen3 1.7B (default) | 333 k | −34% (−45% to −21%) | 3.38 M | +13% (−6% to +37%) | 262 | +19% (+4% to +35%) | 20 of 20 |
| jina-reranker-v3 | 361 k | −29% (−41% to −14%) | 3.21 M | +7% (−9% to +26%) | 254 | +15% (+3% to +28%) | 20 of 20 |
| Qwen3.5 2B | 366 k | −28% (−39% to −14%) | 3.54 M | +18% (−2% to +42%) | 276 | +25% (+9% to +43%) | 20 of 20 |
| Qwen3 0.6B | 381 k | −25% (−37% to −10%) | 3.51 M | +17% (0% to +37%) | 278 | +26% (+13% to +40%) | 20 of 20 |
| SWE-Pruner | 389 k | −23% (−36% to −7%) | 4.20 M | +40% (+14% to +71%) | 295 | +33% (+16% to +53%) | 20 of 20 |
| Qwen2.5-Coder 0.5B | 390 k | −23% (−35% to −8%) | 3.84 M | +28% (+10% to +50%) | 280 | +27% (+14% to +41%) | 20 of 20 |
| Trimming, no ranking | 396 k | −22% (−35% to −7%) | 3.71 M | +24% (+2% to +49%) | 275 | +24% (+9% to +41%) | 20 of 20 |
| Qwen3.5 0.8B (option) | 433 k | −14% (−34% to +10%) | 3.71 M | +24% (+1% to +52%) | 284 | +29% (+12% to +46%) | 20 of 20 |
| Jev 1.16 | 449 k | −11% (−31% to +13%) | 3.06 M | +2% (−18% to +25%) | 254 | +15% (0% to +32%) | 20 of 20 |
| Granite 4.0 1B (option) | 471 k | −7% (−30% to +22%) | 3.41 M | +14% (−7% to +37%) | 284 | +29% (+14% to +45%) | 20 of 20 |
| OpenProvence xsmall | 481 k | −5% (−26% to +20%) | 3.43 M | +14% (−8% to +39%) | 267 | +21% (+6% to +36%) | 20 of 20 |

Likely ranges are 95%, from resampling the runs of each bug.

**Every setup used fewer new tokens than no Spotlight,** by 5% to 34%. For eight of the twelve the likely range is below zero. For Granite 4.0 1B, Jev 1.16, Qwen3.5 0.8B and OpenProvence it is not. A provider sometimes misses its cache and counts old context as new, which adds noise. In a separate check, 9 of 539 follow-up calls lost much of their cached context although omp had resent the earlier messages unchanged, with Spotlight on and off. Three of the 20 Granite runs supply 38% of its uncached input, probably for this reason.

**Part of the trimming result rests on one bug.** Without the fuel bug, trimming alone used 10% fewer new tokens (−24% to +6%), which is within the noise. Qwen3 1.7B, Jev 1.14 and the others with a clear saving keep it whichever single bug is left out.

**No setup re-read less.** Cache re-reads rose by 2% to 40%, clearly so for trimming without ranking, Qwen3.5 0.8B, Qwen2.5-Coder 0.5B and SWE-Pruner. Counting new tokens and re-reads together, no setup used fewer than no Spotlight.

**Every setup made more model calls,** by 15% to 33%, and for all but Jev 1.16 the likely range is above zero. Trimming did its job: the agent received 20% to 36% less tool output. But it then took more steps, probably to fetch lines that had been cut.

**No ranker clearly beats trimming alone.** Against trimming without ranking, Jev 1.14 and Qwen3 1.7B each used 16% fewer new tokens (likely ranges −29% to −1% and −28% to 0%). With eleven rankers tested, results that close to zero could be luck. Granite 4.0 1B used 19% more (−9% to +53%) and Jev 1.16 13% more (−10% to +42%), both within the noise.

**Qwen3 1.7B is the default because of these runs.** It used 29% fewer new tokens than Granite 4.0 1B (−45% to −7%). That is not proof that its ranking is better: the three costly Granite runs above explain much of the gap, the two were compared only after the results were known, and in the earlier runs below the gap was 9% (−24% to +10%), within the noise.

**The result depends on the coding model.** In [earlier runs](bench/results/omp-runs-savant.json) of the same four bugs with `subq-savant-1.4-free`, every setup used 18% to 37% fewer new tokens, and most also re-read less and made fewer calls. With Qwen3 1.7B, new tokens fell by 26% (−37% to −13%) and re-reads by 19% (−33% to 0%). One bug, the lap glitch, supplied all of the drop in re-reads: without it new tokens fell by 16% and re-reads rose by 9%, because runs without Spotlight sometimes became very long there. DeepSeek V4.1 Flash had no such runs, so measure it with your own model.

Each round ran every setup once before the next round, so changes in the cloud model over the day affect them alike. Four batches were run again at the end, because ranking was too slow when they were due. Of 975 rankings, 5 failed, and those outputs were trimmed without ranking. Qwen2.5-Coder 1.5B and Granite 4.0 350M were not run in omp. [Raw numbers](bench/results/omp-runs.json).

### How the omp runs were made

- **Tasks:** four real bug fixes from [RaceIQ](https://github.com/SpeedHQ/RaceIQ), listed in [`bench/tasks.json`](bench/tasks.json). The agent gets the bug description and the code from just before the fix, without git history.
- **Scoring:** the tests from the original fix are added after the agent stops. They fail before the real fix and pass after it. "Bugs fixed" counts runs whose fix passes, even when omp was stopped at the 4-minute limit (one run was, already fixed).
- **Load:** four omp runs at a time.
- **Model:** DeepSeek V4.1 Flash through OpenCode Go (`opencode-go/deepseek-v4.1-flash`) at low effort, with the same prompt and tools on both sides and no personal rules or skills. The model is a cloud model; only the ranking is local, except in the Jev rows. Use `--model` to pick another, and compare only runs made with the same one.
- **Packages:** all runs share one set of installed packages, which is write-protected and separate from Bun's cache, so no run can change them.
- **Counting:** each model reply is counted once, with the token numbers the provider reports for it. Input excludes cached tokens, so nothing is counted twice within a reply.
- **Other extensions:** none.
- **Settings:** omp normally skips ranking on a random share of outputs. Both shares are set to 0.
- **Validity checks:** the script refuses to start when ranking is slow, and marks a run invalid when more than 10% of rankings fail or a "no ranking" run (called "off" in the script) gets one.

The script covers the no-ranking and Granite rows. The other rows used the same script with a different ranking server behind it; that wrapper is not included. The published rerankers got only the goal, not the task and earlier commands that the other models also get. Run the script on Windows with a clone of RaceIQ and [Bun](https://bun.sh):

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
- **Macs are experimental.** The server and ranking ran on a small Apple Silicon test machine from GitHub, but about 3,000 tokens took 7.3 seconds there with Qwen3 1.7B, which is past the same limit. The other models and faster Macs have not been measured, and the plugin has not been tried inside omp on a Mac. If yours is too slow, use a [preferred server](#use-a-faster-machine-on-your-network) with an NVIDIA GPU.
- **Very long outputs** are right at that limit: 3,000 log lines full of numbers took 5.1 seconds with Qwen3 1.7B, 4.0 to 4.8 with Granite and 5.1 with Qwen3.5 0.8B, and longer when another program was using the GPU. The server gives up on an output once it is clearly going to miss the limit, so other sessions are not held up, and omp trims that output without ranking.
- **All sessions share one server**, which ranks one output at a time. A request that has waited 4 seconds is dropped, and omp trims that output without ranking.
- **Ranking can miss.** In the function test Qwen3 1.7B dropped about a quarter of the relevant lines, Granite a fifth and Qwen3.5 0.8B about a third.
- **The settings rows use an omp internal**, so an omp update could hide them or stop the plugin from loading.

## Licence

[MIT](LICENSE). The models are downloaded separately under their own licences.
