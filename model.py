import pathlib

from huggingface_hub import hf_hub_download
from tqdm import tqdm

MODEL = "Qwen/Qwen3-1.7B-Base"
# A fixed commit lets cached files load without contacting Hugging Face.
REVISION = "ea980cb0a6c2ae4b936e82123acc929f1cec04c1"
FILES = ("config.json", "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "model.safetensors")


def fetch(report=lambda text: None, cache_dir=None, model=MODEL, revision=REVISION):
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

    for name in FILES:
        path = hf_hub_download(model, name, revision=revision, cache_dir=cache_dir, tqdm_class=Progress)
    report("loading")
    return pathlib.Path(path).parent
