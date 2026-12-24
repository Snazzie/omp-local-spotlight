import copy
import json
import time

import torch
import torch.nn.functional as F
from transformers import AttentionInterface, AutoModelForCausalLM, AutoTokenizer, DynamicCache

# Window times vary by about a third, so a request is given up only if it would miss even at a faster pace.
FASTER_PACE = 0.7
KINDS = ("last_sum", "last_max", "mean_sum", "mean_max")
MAX_ITEM_TOKENS = 256
WINDOW_TOKENS = 8000
PROBE = "To get {intent}, the key line is: `"
BLANK_PROBE = PROBE.replace("{intent}", "anything")
MODES = ("raw", "lift", "both")


class Probe:
    active = False
    doc_start = 0
    line_of_token: torch.Tensor
    lines = 0
    layers: list[torch.Tensor] = []


def reading_attention(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
    groups = module.num_key_value_groups
    key = key.repeat_interleave(groups, dim=1)
    value = value.repeat_interleave(groups, dim=1)
    asked, total = query.shape[2], key.shape[2]
    mask = None
    if asked != total:
        mask = torch.ones(asked, total, dtype=torch.bool, device=query.device).tril(total - asked)
    if Probe.active:
        Probe.layers.append(line_attention(query[0], key[0], scaling, mask))
    out = F.scaled_dot_product_attention(query, key, value, attn_mask=mask, is_causal=mask is None, scale=scaling)
    return out.transpose(1, 2).contiguous(), None


def line_attention(query, key, scaling, mask):
    logits = (query @ key.transpose(1, 2)).float() * scaling
    weights = logits.masked_fill_(~mask, float("-inf")).softmax(-1)
    doc = weights[:, :, Probe.doc_start : Probe.doc_start + len(Probe.line_of_token)]
    index = Probe.line_of_token.expand(doc.shape[0], -1)
    out = []
    for tokens in (doc[:, -1], doc.mean(1)):
        empty = torch.zeros(doc.shape[0], Probe.lines, device=doc.device)
        out.append(empty.scatter_add(1, index, tokens))
        out.append(empty.scatter_reduce(1, index, tokens, "amax"))
    return torch.stack(out)


AttentionInterface.register("reading", reading_attention)


class Scorer:
    def __init__(self, folder, heads_file=None):
        """Without a heads file every layer runs, which calibration needs."""
        self.device = torch.accelerator.current_accelerator(check_available=True)
        if self.device is None:
            raise SystemExit("no supported GPU: needs an NVIDIA GPU or an Apple Silicon Mac")
        self.tokenizer = AutoTokenizer.from_pretrained(folder)
        model = AutoModelForCausalLM.from_pretrained(folder, dtype=torch.bfloat16, attn_implementation="reading")
        self.model = model.model
        kinds = getattr(self.model.config, "layer_types", None) or ["full_attention"] * len(self.model.layers)
        # Heads are numbered by attention layer. Qwen3.5 has other layers in between, which attend to nothing.
        attending = [i for i, kind in enumerate(kinds) if kind != "linear_attention"]
        self.recurrent = len(attending) < len(kinds)
        self.depth = len(attending)
        if heads_file:
            chosen = json.loads(heads_file.read_text())
            self.kind = KINDS.index(chosen["kind"])
            self.mode = chosen["mode"]
            self.layers, self.heads = map(list, zip(*chosen["heads"]))
            self.model.layers = self.model.layers[: attending[max(self.layers)] + 1]
            self.model.config.num_hidden_layers = len(self.model.layers)
        self.model.to(self.device).eval()

    def encode(self, texts):
        return self.tokenizer(texts, add_special_tokens=False)["input_ids"]

    @torch.inference_mode()
    def features(self, items, probes, context=""):
        """Per probe, attention per [layer, kind, head, item]; and the tokens read."""
        head = self.encode([f"{context}\n"])[0]
        rows = [ids[:MAX_ITEM_TOKENS] for ids in self.encode([item + "\n" for item in items])]
        prefix = head + [token for row in rows for token in row]
        Probe.doc_start = len(head)
        Probe.line_of_token = torch.tensor([i for i, row in enumerate(rows) for _ in row], device=self.device)
        Probe.lines = len(items)
        cache = DynamicCache(config=self.model.config) if self.recurrent else DynamicCache()
        self.model(input_ids=torch.tensor([prefix], device=self.device), cache=cache, use_cache=True)
        read, found = len(prefix), []
        for tail in self.encode(["\n" + probe for probe in probes]):
            Probe.layers = []
            Probe.active = True
            # A recurrent layer's state cannot be rewound, so each probe reads from its own copy.
            branch = copy.deepcopy(cache) if self.recurrent else cache
            try:
                self.model(input_ids=torch.tensor([tail], device=self.device), cache=branch, use_cache=True)
            finally:
                Probe.active = False
            if not self.recurrent:
                cache.crop(-len(tail))
            read += len(tail)
            found.append(torch.stack(Probe.layers))
        return found, read

    def windows(self, items):
        window, used = [], 0
        for item, ids in zip(items, self.encode([item + "\n" for item in items])):
            size = min(len(ids), MAX_ITEM_TOKENS)
            if window and used + size > WINDOW_TOKENS:
                yield window
                window, used = [], 0
            window.append(item)
            used += size
        yield window

    def score(self, items, probes, context="", deadline=None):
        """Per probe, one 0-1 score per item; and the tokens read.

        Raises TimeoutError once the items left clearly cannot be read by the deadline (time.monotonic)."""
        asked = list(probes) if self.mode == "raw" else [*probes, BLANK_PROBE]
        parts, tokens, read = [[] for _ in asked], 0, 0
        windows = list(self.windows(items))
        began = time.monotonic()
        for window in windows:
            found, count = self.features(window, asked, context)
            for part, attention in zip(parts, found):
                part.append(attention[self.layers, self.kind, self.heads])
            tokens += count
            read += len(window)
            if deadline is not None and read < len(items):
                # The GPU runs behind Python, so without waiting for it every window would look instant.
                torch.accelerator.synchronize()
                now = time.monotonic()
                if now + FASTER_PACE * (now - began) * (len(items) - read) / read > deadline:
                    raise TimeoutError(f"read {read}")
        found = [torch.cat(part, -1) for part in parts]
        return [combine(answer, found[-1], self.mode).tolist() for answer in found[: len(probes)]], tokens


def shares(attention):
    return attention / attention.sum(-1, keepdim=True).clamp_min(1e-9)


def combine(asked, blank, mode):
    """[heads, lines] attention to one score per line, scaled so the top line is 1."""
    asked, blank = shares(asked).mean(0), shares(blank).mean(0)
    floor = 0.1 / asked.shape[-1]
    lift = (asked + floor) / (blank + floor)
    scores = {"raw": asked, "lift": lift, "both": asked * lift}[mode]
    return scores / scores.max().clamp_min(1e-9)
