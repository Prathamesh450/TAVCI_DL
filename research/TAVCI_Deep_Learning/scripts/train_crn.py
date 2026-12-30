from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research.TAVCI_Deep_Learning.data import CRNDataset, assert_group_split_disjoint, read_jsonl
from research.TAVCI_Deep_Learning.features import FEATURE_NAMES
from research.TAVCI_Deep_Learning.models import CRN, CRNConfig
from research.TAVCI_Deep_Learning.training import TrainConfig, train_crn


def main() -> int:
    parser = argparse.ArgumentParser(description="Train the CRN only from an independently labelled, image-grouped manifest.")
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--weight-decay", type=float, default=0.0001)
    parser.add_argument("--optimizer", choices=("adam", "adamw"), default="adamw")
    parser.add_argument("--scheduler", choices=("reduce_on_plateau", "none"), default="reduce_on_plateau")
    parser.add_argument("--hidden-dims", default="64,32")
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--resume-from", type=Path)
    parser.add_argument("--no-class-weights", action="store_true")
    parser.add_argument("--single-researcher-review-metrics", type=Path,
                        help="Required to approve solo-human labels; metrics must show enough repeated items and agreement.")
    parser.add_argument("--minimum-repeat-agreement", type=float, default=0.70)
    parser.add_argument("--minimum-repeat-pairs", type=int, default=10)
    args = parser.parse_args()
    rows = read_jsonl(args.manifest)
    assert_group_split_disjoint(rows)
    train_ds = CRNDataset(args.manifest, split="train")
    val_ds = CRNDataset(args.manifest, split="validation")
    calibration_ds = CRNDataset(args.manifest, split="calibration")
    if not any(r.get("split") == "test" for r in rows):
        parser.error("manifest must include a held-out test split")
    label_sources = sorted({str(r.get("label_source", "unknown")) for r in rows})
    approved_sources = {"human_adjudicated", "human_consensus", "expert_review", "coco_verified_positive",
                        "repope_corrected_ground_truth"}
    solo_source = "human_single_researcher_phase29"
    labels_approved = all(source.casefold() in approved_sources | {solo_source} for source in label_sources)
    repeat_metrics = None
    solo_protocol_approved = True
    if solo_source in {source.casefold() for source in label_sources}:
        if not args.single_researcher_review_metrics or not args.single_researcher_review_metrics.is_file():
            labels_approved = False
            solo_protocol_approved = False
        else:
            repeat_metrics = json.loads(args.single_researcher_review_metrics.read_text(encoding="utf-8"))
            agreement = repeat_metrics.get("repeat_exact_agreement")
            enough = int(repeat_metrics.get("repeat_pairs_saved", 0)) >= args.minimum_repeat_pairs
            solo_protocol_approved = enough and isinstance(agreement, (int, float)) and agreement >= args.minimum_repeat_agreement
            labels_approved = labels_approved and solo_protocol_approved
    all_rights_cleared = all(r.get("dataset_kind") == "rights_cleared_public_images" for r in rows)
    benchmark_only = any(str(r.get("dataset_kind", "")).startswith("public_benchmark") for r in rows)
    metadata = {"dataset_kind": "rights_cleared_public_images" if all_rights_cleared else "unattested_claim_dataset",
                "synthetic_labels": any(str(r.get("label_source", "")).casefold().startswith("synthetic") for r in rows),
                "source_image_grouped_split": True, "requires_human_claim_labels": True,
                "claim_label_sources_approved": labels_approved,
                "label_sources": label_sources, "claim_label_counts": {"incorrect": sum(int(r["label"]) == 1 for r in rows),
                                                                          "correct": sum(int(r["label"]) == 0 for r in rows)},
                "benchmark_only": benchmark_only,
                "claim_task_scope": "benchmark_object_existence_only" if benchmark_only else "natural_caption_claim_review",
                "single_researcher_repeat_metrics": repeat_metrics,
                "single_researcher_protocol_approved": solo_protocol_approved}
    hidden = tuple(int(x) for x in args.hidden_dims.split(",") if x.strip())
    cfg = TrainConfig(epochs=args.epochs, batch_size=args.batch_size, learning_rate=args.learning_rate,
                      weight_decay=args.weight_decay, optimizer=args.optimizer, scheduler=args.scheduler,
                      seed=args.seed, use_class_weights=not args.no_class_weights)
    result = train_crn(CRN(CRNConfig(input_dim=len(FEATURE_NAMES), hidden_dims=hidden, dropout=args.dropout)),
                       train_ds, val_ds, args.output_dir, config=cfg, device=args.device,
                       dataset_metadata=metadata, calibration_dataset=calibration_ds,
                       resume_from=args.resume_from)
    print(json.dumps({"metrics": result["metrics"], "checkpoint": result["checkpoint"],
                      "research_eligible": result["metrics"]["research_eligible"],
                      "label_sources": label_sources}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
