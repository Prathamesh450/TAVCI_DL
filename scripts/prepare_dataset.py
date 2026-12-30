#!/usr/bin/env python
"""Download / organise the Flickr8k dataset (and optionally the pretrained models).

Layout produced (relative to the project root)::

    data/captions/Flickr8k.token.txt           # image#k <TAB> caption
    data/captions/Flickr_8k.devImages.txt      # official validation split
    data/captions/Flickr_8k.testImages.txt     # official test split
    data/images/<id>.jpg                       # flat folder of extracted images

No training is done in this project, so the official *train* images are never
needed; by default only the dev (validation) and test images are extracted.

Examples
--------
    python scripts/prepare_dataset.py                       # dev + test images (2000 images, ~270 MB)
    python scripts/prepare_dataset.py --max-val 100 --max-test 200
    python scripts/prepare_dataset.py --archive path/to/Flickr8k_Dataset.zip
    python scripts/prepare_dataset.py --download-models     # BLIP + CLIP weights (needs huggingface.co)

Source: community mirror of the Flickr8k dataset (Hodosh et al., 2013) on GitHub.
Check the dataset's terms of use; it is distributed for research purposes.
"""
from __future__ import annotations

import argparse
import re
import shutil
import sys
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))  # works with `python -I` too

from config import (CAPTIONS_DIR, CLIP_MODEL, IMAGES_DIR, MODEL_CACHE_DIR,  # noqa: E402
                    PRIMARY_CAPTIONER, SECONDARY_CAPTIONER, DATA_DIR, ensure_dirs)

BASE = "https://github.com/jbrownlee/Datasets/releases/download/Flickr8k"
TEXT_URL = f"{BASE}/Flickr8k_text.zip"
IMAGES_URL = f"{BASE}/Flickr8k_Dataset.zip"
DOWNLOAD_DIR = DATA_DIR / "_downloads"
TEXT_FILES = ["Flickr8k.token.txt", "Flickr_8k.trainImages.txt",
              "Flickr_8k.devImages.txt", "Flickr_8k.testImages.txt"]
SAFE_NAME = re.compile(r"^[A-Za-z0-9_\-]+\.jpg$")


def download(url: str, dest: Path) -> Path:
    """Stream ``url`` to ``dest`` (skipped if it already exists and is a valid zip)."""
    import requests
    if dest.exists() and zipfile.is_zipfile(dest):
        print(f"[skip] {dest.name} already downloaded")
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    print(f"[download] {url}")
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("Content-Length", 0))
        done = 0
        with open(part, "wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 20):
                f.write(chunk)
                done += len(chunk)
                if total:
                    print(f"\r  {done / 1e6:8.1f} / {total / 1e6:.1f} MB", end="", flush=True)
    print()
    part.rename(dest)
    if not zipfile.is_zipfile(dest):
        raise RuntimeError(f"Downloaded file is not a valid zip archive: {dest}")
    return dest


def extract_text(zip_path: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as z:
        names = {Path(n).name: n for n in z.namelist() if not n.endswith("/") and "__MACOSX" not in n}
        for fname in TEXT_FILES:
            if fname not in names:
                print(f"[warn] {fname} not found in {zip_path.name}")
                continue
            with z.open(names[fname]) as src, open(out_dir / fname, "wb") as dst:
                shutil.copyfileobj(src, dst)  # basename only: no path traversal
            print(f"[ok] captions/{fname}")


def read_split(path: Path) -> list[str]:
    return [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def extract_images(zip_path: Path, wanted: set[str], out_dir: Path) -> int:
    """Extract only the wanted JPEG files into a flat directory (safe: basenames only)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    with zipfile.ZipFile(zip_path) as z:
        for info in z.infolist():
            if info.is_dir() or "__MACOSX" in info.filename:
                continue
            name = Path(info.filename).name
            if name in wanted and SAFE_NAME.match(name):
                target = out_dir / name
                if not target.exists():
                    with z.open(info) as src, open(target, "wb") as dst:
                        shutil.copyfileobj(src, dst)
                n += 1
    return n


def download_models(include_secondary: bool) -> None:
    """Pre-fetch model weights (only the safetensors OR the .bin format, not both)."""
    try:
        from huggingface_hub import list_repo_files, snapshot_download
    except ImportError:
        sys.exit("huggingface_hub is not installed (pip install -r requirements.txt)")
    repos = [PRIMARY_CAPTIONER, CLIP_MODEL] + ([SECONDARY_CAPTIONER] if include_secondary else [])
    for repo in repos:
        try:
            files = list_repo_files(repo)
            weights = "*.safetensors" if any(f.endswith(".safetensors") for f in files) else "*.bin"
            allow = ["*.json", "*.txt", "*.model", weights]
            print(f"[models] {repo} ({weights}) ...")
            snapshot_download(repo, cache_dir=MODEL_CACHE_DIR, allow_patterns=allow)
            print(f"[ok] {repo}")
        except Exception as exc:
            print(f"[error] could not download {repo}: {exc}\n"
                  "        This machine may not be able to reach huggingface.co.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--max-val", type=int, default=0, help="extract at most N dev images (0 = all 1000)")
    ap.add_argument("--max-test", type=int, default=0, help="extract at most N test images (0 = all 1000)")
    ap.add_argument("--archive", type=Path, help="use an already downloaded Flickr8k_Dataset.zip")
    ap.add_argument("--text-archive", type=Path, help="use an already downloaded Flickr8k_text.zip")
    ap.add_argument("--captions-only", action="store_true", help="skip the (large) image archive")
    ap.add_argument("--download-models", action="store_true", help="pre-download BLIP and CLIP weights")
    ap.add_argument("--with-secondary", action="store_true", help="with --download-models: also ViT-GPT2")
    args = ap.parse_args()

    ensure_dirs()
    if args.download_models:
        download_models(args.with_secondary)

    text_zip = args.text_archive or download(TEXT_URL, DOWNLOAD_DIR / "Flickr8k_text.zip")
    extract_text(text_zip, CAPTIONS_DIR)
    if args.captions_only:
        return

    dev = read_split(CAPTIONS_DIR / "Flickr_8k.devImages.txt")
    test = read_split(CAPTIONS_DIR / "Flickr_8k.testImages.txt")
    if args.max_val:
        dev = dev[: args.max_val]
    if args.max_test:
        test = test[: args.max_test]
    img_zip = args.archive or download(IMAGES_URL, DOWNLOAD_DIR / "Flickr8k_Dataset.zip")
    n = extract_images(img_zip, set(dev) | set(test), IMAGES_DIR)
    print(f"[ok] {n} images available in {IMAGES_DIR.relative_to(PROJECT_ROOT)} "
          f"(requested {len(set(dev) | set(test))})")


if __name__ == "__main__":
    main()
