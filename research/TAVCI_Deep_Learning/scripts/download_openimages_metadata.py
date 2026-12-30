"""Fetch the small official metadata files used to select the Phase 28 subset."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from urllib.request import Request, urlopen


FILES = {
    "validation-images-with-rotation.csv": "https://storage.googleapis.com/openimages/2018_04/validation/validation-images-with-rotation.csv",
    "validation-annotations-bbox.csv": "https://storage.googleapis.com/openimages/2018_04/validation/validation-annotations-bbox.csv",
    "class-descriptions-boxable.csv": "https://storage.googleapis.com/openimages/2018_04/class-descriptions-boxable.csv",
    "open_images_validation_captions.jsonl": "https://storage.googleapis.com/localized-narratives/annotations/open_images_validation_captions.jsonl",
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    inventory = []
    for name, url in FILES.items():
        target = args.output_dir / name
        if target.is_file() and not args.overwrite:
            inventory.append({"name": name, "url": url, "bytes": target.stat().st_size,
                              "sha256": hashlib.sha256(target.read_bytes()).hexdigest(), "reused": True})
            continue
        temporary = target.with_suffix(target.suffix + ".part")
        request = Request(url, headers={"User-Agent": "TAVCI-Phase28-metadata/1.0"})
        digest = hashlib.sha256(); size = 0; started = time.time()
        with urlopen(request, timeout=60) as response, temporary.open("wb") as stream:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                stream.write(chunk); digest.update(chunk); size += len(chunk)
        temporary.replace(target)
        inventory.append({"name": name, "url": url, "bytes": size, "sha256": digest.hexdigest(),
                          "reused": False, "elapsed_seconds": round(time.time() - started, 3)})
        print(json.dumps(inventory[-1]), flush=True)
    (args.output_dir / "metadata_inventory.json").write_text(json.dumps(inventory, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
