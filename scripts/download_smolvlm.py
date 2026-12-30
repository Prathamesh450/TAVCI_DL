"""Explicitly download the pinned SmolVLM-Instruct snapshot into a local cache."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from huggingface_hub import snapshot_download


MODEL_ID = "HuggingFaceTB/SmolVLM-Instruct"
MODEL_REVISION = "bb436dc36521da6d8cf80a8fdeb12e6b2e323f81"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path(os.environ.get("EAIC_MODEL_CACHE", Path.home() / ".cache" / "huggingface" / "hub")),
        help="Hugging Face cache directory (default: EAIC_MODEL_CACHE or the user's cache)",
    )
    args = parser.parse_args()
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    path = snapshot_download(
        repo_id=MODEL_ID,
        revision=MODEL_REVISION,
        cache_dir=str(args.cache_dir),
        token=False,
    )
    print(f"Downloaded {MODEL_ID}@{MODEL_REVISION} to {path}")
    print("Review the model card and license before use or redistribution.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

