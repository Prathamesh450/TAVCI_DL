from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research.TAVCI_Deep_Learning.data import DACNNDataset
from research.TAVCI_Deep_Learning.metrics import recommendation_utility
from research.TAVCI_Deep_Learning.models import DACNN
from research.TAVCI_Deep_Learning.training import _dacnn_metrics, load_checkpoint


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate a DA-CNN checkpoint on a held-out manifest split.")
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--image-size", type=int, default=160)
    parser.add_argument("--split", default="test", choices=("validation", "test"))
    parser.add_argument("--image-root", type=Path)
    parser.add_argument("--recommendation-threshold", type=float, default=0.0)
    parser.add_argument("--allow-ineligible", action="store_true")
    args = parser.parse_args()
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else
                          "cpu" if args.device == "auto" else args.device)
    ckpt = load_checkpoint(args.checkpoint, expected_kind="da_cnn", map_location=device,
                           require_research_eligible=not args.allow_ineligible)
    model = DACNN(ckpt["config"]); model.load_state_dict(ckpt["model_state_dict"]); model.to(device).eval()
    ds = DACNNDataset(args.manifest, split=args.split, image_size=args.image_size, image_root=args.image_root)
    collected = {k: [] for k in ("class_y", "class_p", "severity_y", "severity_p", "benefit_y", "benefit_p",
                                 "benefit_scalar_y", "benefit_scalar_p")}
    loader = DataLoader(ds, batch_size=32, shuffle=False)
    with torch.inference_mode():
        for batch in loader:
            out = model(batch["image"].to(device))
            collected["class_y"].extend(batch["degradation_label"].tolist())
            collected["class_p"].extend(out["degradation_logits"].argmax(1).cpu().tolist())
            collected["severity_y"].extend(batch["severity"].tolist())
            collected["severity_p"].extend(out["severity"].cpu().tolist())
            mask = batch["benefit_mask"].numpy().astype(bool)
            if mask.any():
                target_benefits = batch["benefits"].numpy()
                predicted_benefits = out["enhancement_benefit"].cpu().numpy()
                collected["benefit_scalar_y"].extend(target_benefits[mask].tolist())
                collected["benefit_scalar_p"].extend(predicted_benefits[mask].tolist())
                complete_rows = mask.all(axis=1)
                if complete_rows.any():
                    collected["benefit_y"].extend(target_benefits[complete_rows].tolist())
                    collected["benefit_p"].extend(predicted_benefits[complete_rows].tolist())
    metrics = _dacnn_metrics(collected, tune_threshold=args.split == "validation")
    if collected["benefit_y"]:
        metrics["enhancement_benefit"]["recommendation"]["utility_at_supplied_threshold"] = recommendation_utility(
            np.asarray(collected["benefit_y"], dtype=float), np.asarray(collected["benefit_p"], dtype=float),
            threshold=args.recommendation_threshold)
    metrics.update({"evaluation_split": args.split, "checkpoint_research_eligible": bool(ckpt.get("research_eligible")),
                    "checkpoint_benefit_label_count_train": ckpt.get("benefit_label_count_train", 0),
                    "test_source_dataset": ckpt.get("dataset_metadata", {}).get("source_dataset")})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
