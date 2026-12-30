"""Create Phase 31 architecture and ablation figures from measured result JSON."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np

ROOT = Path(__file__).resolve().parents[4]
PHASE = ROOT / "research/TAVCI_Deep_Learning/phase31_benchmark_supervised"
OUT = PHASE / "results/figures"


def load(name: str) -> dict:
    return json.loads((PHASE / "results" / name / "comparison.json").read_text(encoding="utf-8"))


def architecture() -> None:
    fig, ax = plt.subplots(figsize=(14, 4.6))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 5)
    ax.axis("off")
    boxes = [
        (0.25, 1.65, 2.2, 1.7, "40 label-free\nvisual and claim\nfeatures"),
        (3.0, 1.65, 1.7, 1.7, "Training-set\nstandardization"),
        (5.2, 1.65, 1.7, 1.7, "Dense layer\n40 → 64"),
        (7.4, 1.65, 1.9, 1.7, "ReLU · BatchNorm\nDropout 0.20"),
        (9.8, 1.65, 1.4, 1.7, "Dense layer\n64 → 32"),
        (11.7, 1.65, 2.0, 1.7, "ReLU · BatchNorm\nDropout · 1 logit"),
    ]
    for x, y, w, h, label in boxes:
        box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.12,rounding_size=0.08",
                             facecolor="#e9f1f7", edgecolor="#315b78", linewidth=1.4)
        ax.add_patch(box)
        ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=10, color="#173447")
    for left, right in ((2.45, 3.0), (4.7, 5.2), (6.9, 7.4), (9.3, 9.8), (11.2, 11.7)):
        ax.add_patch(FancyArrowPatch((left + 0.03, 2.5), (right - 0.03, 2.5), arrowstyle="-|>",
                                     mutation_scale=14, linewidth=1.5, color="#416d89"))
    ax.text(7.0, 4.45, "Claim Reliability Network", ha="center", va="center",
            fontsize=18, weight="bold", color="#173447")
    ax.text(7.0, 0.75,
            "Class-weighted BCE · AdamW · gradient clipping · validation early stopping · separate calibration split",
            ha="center", va="center", fontsize=10, color="#36454f")
    ax.text(7.0, 0.3, "Output is a prioritization probability for the benchmark label; it is not a caption admission decision.",
            ha="center", va="center", fontsize=9, color="#7c3f31")
    fig.tight_layout()
    fig.savefig(OUT / "crn_architecture.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def ablations(repope: dict, mhal: dict) -> None:
    methods = ["logistic_regression_full", "crn_full", "crn_original_image_only",
               "crn_no_transformation_stability", "crn_no_claim_category", "crn_no_clip", "crn_no_owlv2"]
    labels = ["Logistic full", "CRN full", "CRN original\nimage only", "CRN no\ntransform",
              "CRN no claim\ncategory", "CRN no CLIP", "CRN no OWLv2"]
    fig, axes = plt.subplots(1, 2, figsize=(16, 5.5), sharey=True)
    colors = ["#446f8c", "#bc614f", "#7897aa", "#7897aa", "#7897aa", "#d3a248", "#7e9d70"]
    for ax, result, title in ((axes[0], repope, "RePOPE object existence"),
                              (axes[1], mhal, "M-HalDetect response spans")):
        values = [result["methods"][key]["average_precision"] for key in methods]
        ax.bar(range(len(methods)), values, color=colors, width=0.72)
        ax.set_xticks(range(len(methods)), labels, fontsize=8)
        ax.set_title(title, fontsize=12, weight="bold")
        ax.set_ylim(0, 1.08)
        ax.set_ylabel("Average precision (held-out test)")
        ax.grid(axis="y", alpha=0.25)
        for i, value in enumerate(values):
            ax.text(i, value + 0.015, f"{value:.3f}", ha="center", va="bottom", fontsize=8)
    fig.suptitle("CRN feature ablations on frozen image-family test splits", fontsize=15, weight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(OUT / "crn_ablation_comparison.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def mhal_categories(result: dict) -> None:
    table = result.get("per_category", {})
    names = [name for name, values in table.items() if values["logistic_regression_full"]["n"] >= 5]
    x = np.arange(len(names))
    width = 0.36
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for offset, method, label, color in ((-width / 2, "logistic_regression_full", "Logistic regression", "#446f8c"),
                                          (width / 2, "crn_full", "Full CRN", "#bc614f")):
        vals = [table[name][method]["average_precision"] for name in names]
        ax.bar(x + offset, [np.nan if value is None else value for value in vals], width,
               label=label, color=color)
        for i, value in enumerate(vals):
            if value is not None:
                ax.text(x[i] + offset, value + 0.018, f"{value:.2f}", ha="center", fontsize=8)
    counts = [table[name]["logistic_regression_full"]["n"] for name in names]
    positives = [table[name]["logistic_regression_full"]["incorrect"] for name in names]
    ax.set_xticks(x, [f"{name}\nn={n}, inaccurate={p}" for name, n, p in zip(names, counts, positives)])
    ax.set_ylabel("Average precision")
    ax.set_ylim(0, 1.12)
    ax.set_title("M-HalDetect parser-derived claim types\n(small groups are descriptive only)", weight="bold")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT / "mhal_parser_category_results.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    repope, mhal = load("repope_model_comparison"), load("mhal_model_comparison")
    architecture()
    ablations(repope, mhal)
    mhal_categories(mhal)
    print(json.dumps({"output_dir": str(OUT), "figures": sorted(path.name for path in OUT.glob("*.png"))}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
