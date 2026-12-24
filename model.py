import pathlib
from typing import NamedTuple

from huggingface_hub import hf_hub_download
from tqdm import tqdm


class Model(NamedTuple):
    name: str
    # A fixed commit lets cached files load without contacting Hugging Face.
    revision: str
    heads: pathlib.Path


HERE = pathlib.Path(__file__).parent
MODELS = {
    "qwen3-1.7b": Model("Qwen/Qwen3-1.7B-Base", "ea980cb0a6c2ae4b936e82123acc929f1cec04c1", HERE / "heads-qwen3-1.7b.json"),
    "granite-4.0-1b": Model("ibm-granite/granite-4.0-1b-base", "15148e99f8ca689325e2067ba282b23dec6670c7", HERE / "heads-granite-4.0-1b.json"),
    "qwen3.5-0.8b": Model("Qwen/Qwen3.5-0.8B-Base", "dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68", HERE / "heads-qwen3.5-0.8b.json"),
}
DEFAULT = "qwen3-1.7b"
FILES = ("config.json", "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt")
WEIGHTS = ("model.safetensors",)
QWEN35_WEIGHTS = ("model.safetensors.index.json", "model.safetensors-00001-of-00001.safetensors")


def fetch(model, revision, report=lambda text: None, cache_dir=None):
    """Download whatever is missing and return the model's folder."""

    class Progress(tqdm):
        def __init__(self, *args, **options):
            options.pop("name", None)
            super().__init__(*args, **options)
            self.done = self.initial

        def update(self, n=1):
            self.done += n or 0
            if self.total:
                report(f"downloading model {min(100, int(100 * self.done / self.total))}%")
            return super().update(n)

    for name in FILES + (QWEN35_WEIGHTS if model.startswith("Qwen/Qwen3.5-") else WEIGHTS):
        path = hf_hub_download(model, name, revision=revision, cache_dir=cache_dir, tqdm_class=Progress)
    report("loading")
    return pathlib.Path(path).parent
