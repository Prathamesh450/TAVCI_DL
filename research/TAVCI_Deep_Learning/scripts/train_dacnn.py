from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research.TAVCI_Deep_Learning.data import DACNNDataset, assert_group_split_disjoint, read_jsonl
from research.TAVCI_Deep_Learning.models import DACNN, DACNNConfig
from research.TAVCI_Deep_Learning.training import TrainConfig, load_checkpoint, train_dacnn


def main() -> int:
    parser = argparse.ArgumentParser(description="Train the DA-CNN from an existing deterministic image manifest.")
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--image-root", type=Path,
                        help="Image root for a Phase 29 manifest kept separate from the image files.")
    parser.add_argument("--cache-images", action="store_true",
                        help="Cache resized images in compact uint8 form to reduce repeated decode time.")
    parser.add_argument("--metadata", type=Path, help="Dataset metadata JSON; defaults beside the manifest.")
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--image-size", type=int, default=160)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--weight-decay", type=float, default=0.0001)
    parser.add_argument("--optimizer", choices=("adam", "adamw"), default="adamw")
    parser.add_argument("--scheduler", choices=("reduce_on_plateau", "none"), default="reduce_on_plateau")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--resume-from", type=Path)
    parser.add_argument("--initialize-from", type=Path,
                        help="Initialize weights from a prior DA-CNN run for fine-tuning; starts a fresh optimizer.")
    parser.add_argument("--architecture", choices=("cnn", "hybrid", "clip_transfer"), default="cnn")
    parser.add_argument("--class-balance", choices=("none", "inverse", "inverse_sqrt"), default="none")
    parser.add_argument("--early-stopping-patience", type=int, default=8)
    parser.add_argument("--severity-weight", type=float, default=1.0)
    parser.add_argument("--benefit-weight", type=float, default=1.0)
    parser.add_argument("--allow-missing-benefit-labels", action="store_true",
                        help="Train degradation/severity heads while marking the benefit head incomplete.")
    args = parser.parse_args()
    rows = read_jsonl(args.manifest)
    assert_group_split_disjoint(rows)
    benefit_count = sum(sum(v is not None for v in (r.get("enhancement_benefits") or {}).values()) for r in rows)
    if not benefit_count and not args.allow_missing_benefit_labels:
        parser.error("measured enhancement-benefit labels are absent; use --allow-missing-benefit-labels only for partial development")
    train_ds = DACNNDataset(args.manifest, split="train", image_size=args.image_size,
                            image_root=args.image_root, cache_images=args.cache_images)
    val_ds = DACNNDataset(args.manifest, split="validation", image_size=args.image_size,
                          image_root=args.image_root, cache_images=args.cache_images)
    if not any(r.get("split") == "test" for r in rows):
        parser.error("manifest must include a held-out test split")
    meta_path = args.metadata.resolve() if args.metadata else args.manifest.resolve().parent / "dataset_metadata.json"
    source_meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    manifest_digest = hashlib.sha256(args.manifest.resolve().read_bytes()).hexdigest()
    rights_ok = bool(source_meta.get("rights_cleared_confirmed_by_operator"))
    complete = all(len(r.get("enhancement_benefits") or {}) == 4 for r in rows)
    metadata = {"dataset_kind": "rights_cleared_public_images" if rights_ok else "unattested_local_images",
                "synthetic_smoke": False, "source_image_grouped_split": True,
                "requires_measured_benefit_labels": True, "measured_benefit_labels_complete": complete,
                "source_dataset": source_meta.get("source_dataset", "unspecified"),
                "source_image_count": source_meta.get("source_image_count"),
                "manifest_sha256": manifest_digest}
    metadata.update({"phase": 29, "training_architecture": args.architecture,
                     "initialization_checkpoint": str(args.initialize_from.resolve()) if args.initialize_from else None,
                     "class_balance": args.class_balance})
    cfg = TrainConfig(epochs=args.epochs, batch_size=args.batch_size, learning_rate=args.learning_rate,
                      weight_decay=args.weight_decay, optimizer=args.optimizer,
                      scheduler=args.scheduler, seed=args.seed,
                      early_stopping_patience=args.early_stopping_patience)
    backbone_kind = "clip_vit_b32" if args.architecture == "clip_transfer" else "cnn"
    model = DACNN(DACNNConfig(hybrid_statistics=args.architecture in {"hybrid", "clip_transfer"},
                              backbone_kind=backbone_kind))
    if args.initialize_from:
        initial = load_checkpoint(args.initialize_from, expected_kind="da_cnn", map_location="cpu")
        if (bool(initial["config"].get("hybrid_statistics", False)) != (args.architecture in {"hybrid", "clip_transfer"}) or
                initial["config"].get("backbone_kind", "cnn") != backbone_kind):
            parser.error("--initialize-from architecture does not match --architecture")
        model.load_state_dict(initial["model_state_dict"], strict=True)
    result = train_dacnn(model, train_ds, val_ds, args.output_dir,
                         config=cfg, device=args.device, dataset_metadata=metadata, resume_from=args.resume_from,
                         severity_weight=args.severity_weight, benefit_weight=args.benefit_weight,
                         class_balance=args.class_balance)
    print(json.dumps({"metrics": result["metrics"], "checkpoint": result["checkpoint"],
                      "research_eligible": metadata["measured_benefit_labels_complete"] and rights_ok}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
