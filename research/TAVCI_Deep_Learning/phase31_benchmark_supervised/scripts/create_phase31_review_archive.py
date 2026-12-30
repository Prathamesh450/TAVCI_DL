from __future__ import annotations

import hashlib
import json
import zipfile
from datetime import date
from pathlib import Path


PHASE = Path(__file__).resolve().parents[1]
WORKSPACE = PHASE.parents[2]
ARCHIVE_NAME = "TAVCI_PHASE31_BENCHMARK_SUPERVISED_REVIEW.zip"
ARCHIVE = WORKSPACE / ARCHIVE_NAME
SIDECAR = WORKSPACE / f"{ARCHIVE_NAME}.sha256"
MANIFEST = PHASE / "results" / "package_manifest.json"

DOCUMENTS = [
    "README.md",
    "PHASE30_AUDIT.md",
    "PHASE31_RESEARCH_REPORT.md",
    "DATASET_PROVENANCE_AND_LICENSING.md",
    "CAPTION_RECONSTRUCTION_EVALUATION.md",
    "THIRD_PARTY_NOTICES.md",
    "TAVCI_Phase31_Benchmark_Supervised_Research_Report.docx",
    "TAVCI_Phase31_Benchmark_Supervised_Research_Report.pdf",
]
DATA_FILES = [
    "data/frozen_mhal_embedded_manifest.jsonl",
    "data/frozen_mhal_segment_manifest.jsonl",
    "data/frozen_repope_caption_subset.jsonl",
    "data/frozen_repope_manifest.jsonl",
    "data/mhal_embedded_image_manifest.jsonl",
    "data/mhal_image_manifest.jsonl",
    "data/repope_caption_features.jsonl",
    "data/repope_image_manifest.jsonl",
    "features/mhal_embedded/mhal_segment_features.jsonl",
    "features/mhal_embedded/feature_report.json",
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    selected: dict[Path, str] = {}
    for relative in DOCUMENTS + DATA_FILES:
        source = PHASE / relative
        if not source.is_file():
            raise FileNotFoundError(source)
        selected[source] = source.relative_to(WORKSPACE).as_posix()

    for source in (PHASE / "scripts").glob("*"):
        if source.is_file() and source.suffix.lower() in {".py", ".ps1"}:
            selected[source] = source.relative_to(WORKSPACE).as_posix()

    results_dir = PHASE / "results"
    for source in results_dir.rglob("*"):
        if not source.is_file():
            continue
        if "docx_render" in source.parts:
            continue
        selected[source] = source.relative_to(WORKSPACE).as_posix()

    # The package manifest is regenerated on every build and does not hash itself.
    selected.pop(MANIFEST, None)
    entries = [
        {
            "path": archive_path,
            "size_bytes": source.stat().st_size,
            "sha256": sha256(source),
        }
        for source, archive_path in sorted(selected.items(), key=lambda item: item[1])
    ]
    manifest = {
        "schema": "tavci-phase31-review-package-v1",
        "prepared": date.today().isoformat(),
        "archive": ARCHIVE_NAME,
        "included_file_count_excluding_manifest": len(entries),
        "included_files": entries,
        "excluded": [
            "Extracted COCO image files and source images",
            "Model weights and model cache directories",
            "Raw third-party repository checkouts and incomplete Hugging Face Parquet shards",
            "FaithScore annotation sample with unresolved row-level redistribution terms",
            "HalDec/HalCap records because dataset licensing and release identity remain unresolved",
            "Per-image extraction caches and document-render QA intermediates",
        ],
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    selected[MANIFEST] = MANIFEST.relative_to(WORKSPACE).as_posix()

    if ARCHIVE.exists():
        ARCHIVE.unlink()
    with zipfile.ZipFile(ARCHIVE, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for source, archive_path in sorted(selected.items(), key=lambda item: item[1]):
            archive.write(source, archive_path)

    with zipfile.ZipFile(ARCHIVE) as archive:
        bad_member = archive.testzip()
        if bad_member is not None:
            raise RuntimeError(f"CRC check failed for {bad_member}")
        names = set(archive.namelist())
        required = {
            PHASE.joinpath(name).relative_to(WORKSPACE).as_posix()
            for name in [
                "PHASE31_RESEARCH_REPORT.md",
                "DATASET_PROVENANCE_AND_LICENSING.md",
                "TAVCI_Phase31_Benchmark_Supervised_Research_Report.docx",
                "TAVCI_Phase31_Benchmark_Supervised_Research_Report.pdf",
                "data/repope_caption_features.jsonl",
                "features/mhal_embedded/mhal_segment_features.jsonl",
                "results/repope_model_comparison/comparison.json",
                "results/mhal_model_comparison/comparison.json",
                "results/checkpoint_inventory.json",
                "results/faithscore_execution_blocker.json",
                "results/regression_test_report.json",
                "results/figures/crn_ablation_comparison.png",
            ]
        }
        missing = sorted(required - names)
        if missing:
            raise RuntimeError(f"Archive is missing required entries: {missing}")
        if any(name.lower().endswith((".jpg", ".jpeg")) for name in names):
            raise RuntimeError("Raw image files must not be included in this archive")

    archive_hash = sha256(ARCHIVE)
    SIDECAR.write_text(f"{archive_hash}  {ARCHIVE_NAME}\n", encoding="ascii")
    print(
        json.dumps(
            {
                "archive": str(ARCHIVE),
                "bytes": ARCHIVE.stat().st_size,
                "sha256": archive_hash,
                "sidecar": str(SIDECAR),
                "files": len(selected),
                "zip_test": "passed",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
