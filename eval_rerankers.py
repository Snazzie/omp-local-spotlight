# /// script
# requires-python = "==3.11.*"
# dependencies = ["torch==2.14.1", "transformers==4.57.1", "safetensors", "pydantic", "numpy", "sentencepiece", "protobuf", "nltk", "fast-bunkai"]
#
# [tool.uv.sources]
# torch = { index = "pytorch-cu126" }
#
# [[tool.uv.index]]
# name = "pytorch-cu126"
# url = "https://download.pytorch.org/whl/cu126"
# explicit = true
# ///
"""Score three published rerankers on the held-out line-ranking samples.

Runs their own model code, fixed to versions that were read first. Keep it out of the plugin's environment.

usage: uv run --script eval_rerankers.py swe-pruner|open-provence|jina-v3
"""

import hashlib
import importlib
import json
import pathlib
import statistics
import sys
import tempfile
import time
import urllib.request

import numpy as np
import torch
from huggingface_hub import snapshot_download

from eval_jev import score

SWE_CODE = "https://raw.githubusercontent.com/Ayanami1314/swe-pruner/96171b5f3ecaf89745cbeb436c8893b57f3400bd/swe-pruner/src/swe_pruner/"
SWE_FILES = {
    "__init__.py": "2a5a3cb2b60e76a2c7a3e5e9c79a43b2cc198e703229725a1664f01cf40a0112",
    "configuration.py": "49b06cc6d26a53db1abf36a614fd0cf8dec42d7b04717add56ab26ece6618621",
    "model_structure.py": "a9985c6b45260b51a20d94afe087a7307753d0616e0a3a69cc52ce83440e911c",
    "swepruner.py": "b19d6e3136077e32e6a3b9b86e5ed43eb3803c7a4b9d34bcdf2038f39960d1a7",
    "prune_wrapper.py": "80cd0912af1b8eb7a98e5801aedfab82d811b5704f5e26b3f237b3f4092b9e67",
}
JINA_DOCUMENTS = 64


def swe_pruner(folder):
    code = pathlib.Path(tempfile.mkdtemp())
    (code / "swe_pruner").mkdir()
    for name, digest in SWE_FILES.items():
        with urllib.request.urlopen(SWE_CODE + name, timeout=60) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != digest:
            raise SystemExit(f"{name} is not the version that was reviewed")
        (code / "swe_pruner" / name).write_bytes(data)
    sys.path.insert(0, str(code))
    wrapper = importlib.import_module("swe_pruner.prune_wrapper")
    config = importlib.import_module("swe_pruner.configuration").SwePrunerConfig.from_pretrained(folder)
    config._name_or_path = folder
    model = wrapper.SwePrunerForCodePruning(config)
    from safetensors.torch import load_file

    missing, unexpected = model.load_state_dict(load_file(f"{folder}/model.safetensors"), strict=False)
    print("missing weights:", missing, "unexpected:", unexpected)
    model = model.to("cuda", torch.bfloat16).eval()
    model._device = torch.device("cuda")

    def rank(lines, question):
        text = "\n".join(lines)
        # Its own prune() pads every input to 8,192 tokens. The padding is masked out, so leaving it off only saves time and memory.
        fixed = wrapper.build_input_for_llm(question, text, model.tokenizer, max_length=token_length(text, question), instruction=model.instruction)
        offsets = fixed["code_offsets"]
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
            logits = model(input_ids=fixed["input_ids"].cuda(), attention_mask=fixed["attention_mask"].cuda()).token_logits.float()
        kept = torch.sigmoid(logits[0, fixed["doc_start"] : fixed["doc_end"]]).cpu().tolist()
        by_line = wrapper.aggregate_token_scores_to_lines(text, [("", score) for score in kept], offsets)
        return [by_line.get(number, 0.0) for number in range(1, len(lines) + 1)]

    def token_length(text, question):
        prefix = '<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n'
        suffix = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        parts = (prefix, wrapper.format_instruction(model.instruction, question), text, suffix)
        return sum(len(model.tokenizer.encode(part, add_special_tokens=False)) for part in parts)

    return rank


def open_provence(folder):
    from transformers import AutoModel

    model = AutoModel.from_pretrained(folder, trust_remote_code=True, device="cuda")

    def rank(lines, question):
        # It drops blank lines, so they are left out here and score zero.
        filled = [i for i, line in enumerate(lines) if line.strip()]
        answer = model.process(question, [[lines[i] + "\n" for i in filled]], title=None, return_sentence_metrics=True, show_progress=False)
        (kept,) = answer["sentence_probabilities"]
        scores = [0.0] * len(lines)
        for i, score in zip(filled, kept, strict=True):
            scores[i] = score
        return scores

    return rank


def jina_v3(folder):
    from transformers import AutoModel

    model = AutoModel.from_pretrained(folder, trust_remote_code=True, dtype=torch.bfloat16).cuda().eval()

    @torch.no_grad()
    def rank(lines, question):
        queries, documents, weights = [], [], []
        for start in range(0, len(lines), JINA_DOCUMENTS):
            out = model._compute_single_batch(question, lines[start : start + JINA_DOCUMENTS])
            queries.append(out.query_embeds[0].float().cpu().numpy())
            documents.append(out.doc_embeds[0].float().cpu().numpy())
            weights.append(((1 + out.scores.float().cpu().numpy()) / 2).max())
        return model._calculate_cosine_scores(np.average(queries, axis=0, weights=weights), np.concatenate(documents))[0].tolist()

    return rank


MODELS = {
    "swe-pruner": (swe_pruner, "ayanami-kitasan/code-pruner", "863cee3198c715c9df1faa422a3490e0832bb734"),
    "open-provence": (open_provence, "hotchpotch/open-provence-reranker-xsmall-v1", "d0b611b4d8bb3827c3bca75e0f65c64049011aaf"),
    "jina-v3": (jina_v3, "jinaai/jina-reranker-v3", "d7d7e73b6ea138ced340b83865931b5dfb6c97aa"),
}


def main():
    name = sys.argv[1]
    load, repo, revision = MODELS[name]
    rank_lines = load(snapshot_download(repo, revision=revision, ignore_patterns=["eval_results/*"]))
    rank_lines([f"line {i} of the warm-up text" for i in range(300)], "warm up")
    torch.cuda.reset_peak_memory_stats()
    times, free = [], []

    def rank(_, lines, question):
        torch.cuda.synchronize()
        began = time.perf_counter()
        scores = rank_lines(lines, question)
        times.append((time.perf_counter() - began) * 1000)
        free.append(torch.cuda.mem_get_info()[0] / 1e9)
        if len(scores) != len(lines):
            raise SystemExit(f"{len(scores)} scores for {len(lines)} lines")
        return [float(score) for score in scores]

    facts = score(rank, {"model": repo, "revision": revision, "gpu": torch.cuda.get_device_name()})
    facts |= {"median_ms": round(statistics.median(times)), "max_ms": round(max(times)), "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)}
    (pathlib.Path(__file__).parent / "bench" / "results" / f"model-{name}.json").write_text(json.dumps(facts, indent=1), encoding="utf-8")
    print(json.dumps(facts, indent=1))
    print(f"slowest: {[round(t) for t in sorted(times)[-6:]]} ms; least free GPU memory seen: {min(free):.1f} GB")


if __name__ == "__main__":
    main()
