"""Build and verify the compact Phase 30 CRN research review archive."""
from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PROJECT = ROOT / "research" / "TAVCI_Deep_Learning"
ARCHIVE = PROJECT / "TAVCI_PHASE30_CRN_RESEARCH_REVIEW.zip"
CHECKSUM = Path(str(ARCHIVE) + ".sha256")
CONTENTS = PROJECT / "ARCHIVE_CONTENTS_PHASE30.md"

PROJECT_FILES = (
    "README.md", "PHASE29_REPORT.md", "PHASE30_REPORT.md", "START_HERE_PHASE30.md",
    "data/phase29/review_batch.jsonl",
    "data/phase30/crn_labels_from_ai_weak_supervision.csv",
    "data/phase30/crn_natural_caption_ai_weak_manifest.jsonl",
    "data/phase30/crn_natural_caption_ai_weak_group_stratified.jsonl",
    "data/phase30/crn_natural_caption_ai_weak_scored.jsonl",
    "data/phase30/crn_natural_caption_ai_weak_no_stability.jsonl",
    "data/phase30/human_audit_batch_30.jsonl",
    "data/phase30/phase30_ai_annotations.jsonl",
    "data/phase30/phase30_qwen_vl_qc_annotations.jsonl",
    "data/phase30/phase30_qwen_vl_qc_annotations_normalized.jsonl",
    "data/phase30/phase30_smolvlm_qc_annotations.jsonl",
    "data/phase30/phase30_smolvlm_qc_annotations_v2.jsonl",
    "data/phase30/visual_review/review_order_and_mapping.json",
    "data/phase30/visual_review/gpt_visual_decisions.jsonl",
    "results/annotation_integrity.json",
    "results/independent_vlm_qc_report.json",
    "results/group_stratified_split.json",
    "results/feature_ablation.json",
    "results/original_tavci_heuristic_reconstruction.json",
    "results/baseline_comparison.json",
    "results/baseline_comparison.csv",
    "results/baseline_comparison.png",
    "checkpoints/phase30/crn_natural_caption_ai_weak/best.pt",
    "checkpoints/phase30/crn_natural_caption_ai_weak/history.json",
    "checkpoints/phase30/crn_natural_caption_ai_weak/training_curves.png",
    "checkpoints/phase30/crn_natural_caption_ai_weak/validation_metrics.json",
    "checkpoints/phase30/crn_natural_caption_ai_weak_no_stability/best.pt",
    "checkpoints/phase30/crn_natural_caption_ai_weak_no_stability/history.json",
    "checkpoints/phase30/crn_natural_caption_ai_weak_no_stability/training_curves.png",
    "checkpoints/phase30/crn_natural_caption_ai_weak_no_stability/validation_metrics.json",
    "scripts/phase30_make_annotation_sheets.py",
    "scripts/finalize_phase30_visual_review.py",
    "scripts/phase30_smolvlm_qc.py",
    "scripts/normalize_phase30_qwen_qc.py",
    "scripts/summarize_phase30_model_qc.py",
    "scripts/prepare_crn_dataset.py",
    "scripts/stratify_phase30_grouped_manifest.py",
    "scripts/score_phase30_original_tavci_heuristic.py",
    "scripts/ablate_phase30_feature_group.py",
    "scripts/evaluate_phase30_baselines.py",
    "scripts/train_crn.py",
    "scripts/package_phase30_crn_research_archive.py",
    "data.py", "features.py", "integration.py", "metrics.py", "models.py", "training.py",
)
ROOT_FILES = (
    "pages/1_Visual_Understanding.py",
    "src/tavci.py", "src/vision_types.py", "src/claim_verifier.py", "src/text_matching.py",
    "src/understanding_pipeline.py",
    "tests/test_phase30_integration.py", "tests/test_tavci.py",
    "tests/test_visual_understanding_page.py",
    "research/TAVCI_Deep_Learning/requirements.txt",
)
ALLOWED_PLOTS = {
    "results/baseline_comparison.png",
    "checkpoints/phase30/crn_natural_caption_ai_weak/training_curves.png",
    "checkpoints/phase30/crn_natural_caption_ai_weak_no_stability/training_curves.png",
}


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def selected_files() -> list[Path]:
    missing = [str(PROJECT / rel) for rel in PROJECT_FILES if not (PROJECT / rel).is_file()]
    missing.extend(str(ROOT / rel) for rel in ROOT_FILES if not (ROOT / rel).is_file())
    if missing:
        raise FileNotFoundError("Phase 30 archive is missing required inputs: " + ", ".join(missing))
    return [PROJECT / rel for rel in PROJECT_FILES] + [ROOT / rel for rel in ROOT_FILES]


def main() -> int:
    files = selected_files()
    names = [path.relative_to(ROOT).as_posix() for path in files]
    contents_lines = [
        "# Phase 30 archive contents", "",
        "This review ZIP contains Phase 30 annotation and QC records, weak-label manifests, metrics, source code, tests, and the two CRN checkpoints.",
        "It excludes source image bytes and all generated contact-sheet images. The plotted PNGs are metrics/training charts only.", "",
        "## Included files", "", *[f"- `{name}`" for name in names],
        "- `research/TAVCI_Deep_Learning/ARCHIVE_CONTENTS_PHASE30.md`", "",
    ]
    CONTENTS.write_text("\n".join(contents_lines), encoding="utf-8")
    files.append(CONTENTS)
    names.append(CONTENTS.relative_to(ROOT).as_posix())

    inventory = []
    for path in files:
        inventory.append({"path": path.relative_to(ROOT).as_posix(), "bytes": path.stat().st_size,
                          "sha256": sha256_file(path)})
    manifest = {"schema": "tavci-phase30-review-archive-manifest-v1", "files": inventory}

    with zipfile.ZipFile(ARCHIVE, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in files:
            archive.write(path, path.relative_to(ROOT).as_posix())
        archive.writestr("research/TAVCI_Deep_Learning/phase30_archive_manifest.json",
                         json.dumps(manifest, indent=2, sort_keys=True) + "\n")

    with zipfile.ZipFile(ARCHIVE, "r") as archive:
        bad = archive.testzip()
        if bad:
            raise RuntimeError(f"ZIP integrity check failed at {bad}")
        archive_names = set(archive.namelist())
        if any("__pycache__" in name or name.endswith(".pyc") for name in archive_names):
            raise RuntimeError("archive contains Python cache files")
        if any(name.casefold().endswith((".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"))
               for name in archive_names):
            raise RuntimeError("archive contains source image files")
        included_pngs = {name.removeprefix("research/TAVCI_Deep_Learning/")
                         for name in archive_names if name.casefold().endswith(".png")}
        if included_pngs != ALLOWED_PLOTS:
            raise RuntimeError(f"unexpected PNG files in archive: {sorted(included_pngs)}")
        required = {
            "research/TAVCI_Deep_Learning/PHASE30_REPORT.md",
            "research/TAVCI_Deep_Learning/START_HERE_PHASE30.md",
            "research/TAVCI_Deep_Learning/data/phase30/phase30_ai_annotations.jsonl",
            "research/TAVCI_Deep_Learning/checkpoints/phase30/crn_natural_caption_ai_weak/best.pt",
            "research/TAVCI_Deep_Learning/checkpoints/phase30/crn_natural_caption_ai_weak_no_stability/best.pt",
            "research/TAVCI_Deep_Learning/phase30_archive_manifest.json",
        }
        if not required <= archive_names:
            raise RuntimeError("archive is missing required Phase 30 review files")
        packaged_manifest = json.loads(archive.read("research/TAVCI_Deep_Learning/phase30_archive_manifest.json"))
        for entry in packaged_manifest["files"]:
            if sha256_bytes(archive.read(entry["path"])) != entry["sha256"]:
                raise RuntimeError("packaged file hash mismatch: " + entry["path"])

    digest = sha256_file(ARCHIVE)
    CHECKSUM.write_text(f"{digest}  {ARCHIVE.name}\n", encoding="ascii")
    if sha256_file(ARCHIVE) != digest:
        raise RuntimeError("archive checksum verification failed")
    print(json.dumps({"archive": str(ARCHIVE), "bytes": ARCHIVE.stat().st_size,
                      "files": len(files) + 1, "sha256": digest,
                      "checksum_file": str(CHECKSUM)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
