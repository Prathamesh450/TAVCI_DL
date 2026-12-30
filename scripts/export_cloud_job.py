#!/usr/bin/env python
"""Create a Kaggle batch job ZIP. The image bundle is produced locally; this script never uploads it."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.cloud_jobs import CloudJobError, build_job_manifest, make_job_archive


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", action="append", required=True, type=Path, help="Image to put in the cloud-bound job bundle; repeat for multiple images")
    parser.add_argument("--model", required=True, choices=("smolvlm", "qwen2.5-vl-3b", "qwen2.5-vl-7b"))
    parser.add_argument("--quantization", choices=("none", "4bit", "8bit"))
    parser.add_argument("--verifier", default="none", choices=("none", "smolvlm", "llava-1.5-7b", "qwen2.5-vl-3b", "qwen2.5-vl-7b"))
    parser.add_argument("--category", default=None)
    parser.add_argument("--transform", action="append", dest="transformations")
    parser.add_argument("--tavci", action="store_true")
    parser.add_argument("--no-enhancement", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("TAVCI_cloud_job.zip"))
    parser.add_argument("--confirm-cloud-upload", action="store_true",
                        help="Required: confirm you intend to manually upload these image bytes to a private Kaggle dataset")
    args = parser.parse_args(argv)
    quant = args.quantization or ("none" if args.model == "smolvlm" else "4bit")
    if not args.confirm_cloud_upload:
        parser.error("cloud transfer is opt-in; review the privacy disclosure, then pass --confirm-cloud-upload")
    try:
        total_bytes = sum(p.stat().st_size for p in args.image)
        if total_bytes > 512 * 1024 * 1024:
            raise CloudJobError("selected image files exceed the 512 MiB aggregate limit")
        images = [(p.name, p.read_bytes()) for p in args.image]
        manifest, members = build_job_manifest(images, model_key=args.model, quantization=quant,
                                               cloud_upload_confirmed=args.confirm_cloud_upload,
                                               verifier_key=args.verifier, category_hint=args.category,
                                               enable_enhancement=not args.no_enhancement,
                                               enable_tavci=args.tavci,
                                               transformations=args.transformations or ("denoised", "sharpened", "brightness_contrast", "gamma"),
                                               project_root=ROOT)
        archive = make_job_archive(manifest, members)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_bytes(archive)
    except (OSError, CloudJobError) as exc:
        parser.error(str(exc))
    print(json.dumps({"job_id": manifest["job_id"], "model_key": args.model,
                      "revision": manifest["generator"]["revision"], "images": len(members),
                      "archive_bytes": len(archive), "cloud_destination": "Kaggle private dataset",
                      "network_uploaded": False, "output": str(args.output)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
