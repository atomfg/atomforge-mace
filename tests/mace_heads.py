"""Record the heads of MACE's multihead foundation models, outside atomforge.

Run in a scratch environment with the plugin's "tested" pins, e.g.

    uv run --isolated --no-project --python 3.12 \
        --with mace-torch==0.3.16 --with torch==2.14.0 --with ase==3.29.0 \
        python tests/mace_heads.py

It downloads each checkpoint, loads it with torch and writes
tests/mace_heads.json: per model, the checkpoint URL and the model's `heads`
in the order the model stores them. tests/test_heads.py compares the heads
the spec declares with this file.
"""

import json
import sys
import tempfile
import urllib.request
from importlib.metadata import version
from pathlib import Path

import torch

_FOUNDATIONS = "https://github.com/ACEsuit/mace-foundations/releases/download"

# The multihead models of atomforge_mace.definitions, by model name.
CHECKPOINTS = {
    "mh-0": f"{_FOUNDATIONS}/mace_mh_1/mace-mh-0.model",
    "mh-1": f"{_FOUNDATIONS}/mace_mh_1/mace-mh-1.model",
}


def heads(url: str) -> list[str]:
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / url.rsplit("/", 1)[-1]
        urllib.request.urlretrieve(url, path)
        model = torch.load(path, map_location="cpu", weights_only=False)
        return [str(head) for head in model.heads]


def main() -> None:
    models = {
        model: {"checkpoint": url, "heads": heads(url)}
        for model, url in CHECKPOINTS.items()
    }
    record = {
        "versions": {
            "python": sys.version.split()[0],
            "mace-torch": version("mace-torch"),
            "torch": version("torch"),
        },
        "models": models,
    }
    target = Path(__file__).with_name("mace_heads.json")
    target.write_text(json.dumps(record, indent=2) + "\n")
    print(f"wrote {target}")


if __name__ == "__main__":
    main()
