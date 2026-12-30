"""Run genuine optimization steps on generated fixtures; never a research benchmark."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research.TAVCI_Deep_Learning.features import FEATURE_NAMES
from research.TAVCI_Deep_Learning.models import CRN, CRNConfig, DACNN, DACNNConfig
from research.TAVCI_Deep_Learning.training import TrainConfig, train_crn, train_dacnn


class GeneratedImages:
    def __init__(self, count: int, seed: int) -> None:
        self.rows = []
        self.seed = seed
        for i in range(count):
            self.rows.append({"enhancement_benefits": {"denoising": 0.1, "sharpening": 0.05,
                "brightness_contrast": -0.03, "gamma": 0.02}})
    def __len__(self): return len(self.rows)
    def __getitem__(self, index: int):
        rng = np.random.default_rng(self.seed + index)
        label = index % 5
        base = rng.uniform(0.0, 0.25, size=(3, 64, 64)).astype(np.float32)
        base[:, 16:48, 16:48] += 0.6
        severity = float((index % 4) / 3.0)
        if label == 1:
            base += rng.normal(0, 0.08 + 0.2 * severity, base.shape).astype(np.float32)
        elif label == 2:
            base *= (1.0 - 0.75 * severity)
        elif label == 3:
            tensor = torch.from_numpy(base).unsqueeze(0)
            base = torch.nn.functional.avg_pool2d(tensor, 5, stride=1, padding=2).squeeze(0).numpy()
        elif label == 4:
            base = (base - 0.5) * (1.0 - 0.7 * severity) + 0.5
        base = np.clip(base, 0, 1)
        return {"image": torch.from_numpy((base - 0.5) / 0.5),
                "degradation_label": torch.tensor(label, dtype=torch.long),
                "severity": torch.tensor(severity, dtype=torch.float32),
                "benefits": torch.tensor([0.1, 0.05, -0.03, 0.02], dtype=torch.float32),
                "benefit_mask": torch.ones(4, dtype=torch.bool)}


class GeneratedClaims:
    def __init__(self, count: int, seed: int) -> None:
        rng = np.random.default_rng(seed)
        self.rows = []
        self.x = rng.normal(0, 1, size=(count, len(FEATURE_NAMES))).astype(np.float32)
        self.y = np.asarray([i % 2 for i in range(count)], dtype=np.float32)
        self.x[:, 0] = self.y
    def __len__(self): return len(self.y)
    def __getitem__(self, index: int):
        return {"features": torch.from_numpy(self.x[index]), "label": torch.tensor(self.y[index])}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path,
                        default=ROOT / "research" / "TAVCI_Deep_Learning" / "results" / "synthetic_smoke")
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    args = parser.parse_args(); args.output_dir.mkdir(parents=True, exist_ok=True)
    config = TrainConfig(epochs=3, batch_size=8, learning_rate=0.003, early_stopping_patience=3, seed=27)
    da = train_dacnn(DACNN(DACNNConfig(widths=(8, 16, 24, 32), dropout=0.1)),
                     GeneratedImages(40, 27), GeneratedImages(20, 300), args.output_dir / "da_cnn",
                     config=config, device=args.device,
                     dataset_metadata={"dataset_kind": "synthetic_shapes", "synthetic_smoke": True,
                                       "synthetic_labels": True, "source_image_grouped_split": False,
                                       "requires_measured_benefit_labels": True,
                                       "measured_benefit_labels_complete": False})
    crn_data = GeneratedClaims(64, 27)
    crn = train_crn(CRN(CRNConfig(input_dim=len(FEATURE_NAMES), hidden_dims=(32, 16), dropout=0.1)),
                    crn_data, crn_data, args.output_dir / "crn",
                    config=config, device=args.device,
                    dataset_metadata={"dataset_kind": "synthetic_claims", "synthetic_labels": True,
                                      "source_image_grouped_split": False, "requires_human_claim_labels": True,
                                      "claim_label_sources_approved": False},
                    calibration_dataset=crn_data)
    summary = {"run_type": "software_training_smoke_only", "research_performance_claim": False,
               "device_requested": args.device, "da_cnn": da["metrics"], "crn": crn["metrics"],
               "checkpoints_research_eligible": False,
               "warning": "Generated synthetic fixtures and targets verify optimization/checkpoint code only; they are not image or claim accuracy evidence."}
    (args.output_dir / "smoke_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
