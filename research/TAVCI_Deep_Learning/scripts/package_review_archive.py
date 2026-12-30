"""Build and verify the compact Phase 28 source/research review ZIP."""
from __future__ import annotations

import hashlib
import re
import torch
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
PROJECT = ROOT / "research" / "TAVCI_Deep_Learning"
ARCHIVE = PROJECT / "TAVCI_PHASE28_REAL_TRAINING_REVIEW.zip"
CHECKSUM = Path(str(ARCHIVE) + ".sha256")
MAX_FILE_BYTES = 25 * 1024 * 1024
TEXT_SUFFIXES = {".py", ".md", ".ipynb", ".json", ".jsonl", ".csv", ".txt"}
APP_FILES = (
    ROOT / "pages" / "1_Visual_Understanding.py",
    ROOT / "src" / "understanding_pipeline.py",
    ROOT / "src" / "tavci.py",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def checkpoint_status(path: Path) -> str:
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:
        return f"metadata unreadable ({type(exc).__name__})"
    eligible = bool(payload.get("research_eligible"))
    if eligible:
        return "metadata eligible; performance must be checked in REPORT.md"
    reasons = "; ".join(str(reason) for reason in payload.get("eligibility_reasons", []))
    return "ineligible: " + (reasons or "eligibility requirements not met")


def inventory_text() -> str:
    checkpoints = sorted((PROJECT / "checkpoints").rglob("*.pt")) if (PROJECT / "checkpoints").exists() else []
    synthetic = sorted((PROJECT / "results" / "synthetic_smoke").rglob("*.pt"))
    lines = ["# Checkpoint inventory", "", "Natural-image checkpoints are stored separately from this review ZIP.",
             "The ZIP contains no checkpoint weights. Use the listed path/hash to verify any separately exported model.", ""]
    if checkpoints:
        lines.extend(["| Workspace path | Bytes | SHA-256 | Eligibility metadata |", "|---|---:|---|---|"])
        for path in checkpoints:
            eligible = re.sub(r"[|\r\n]+", " ", checkpoint_status(path))
            lines.append(f"| `{path.relative_to(ROOT).as_posix()}` | {path.stat().st_size} | `{sha256(path)}` | {eligible} |")
    else:
        lines.append("No natural-image checkpoint files are present in the research package directory.")
    if synthetic:
        lines.extend(["", "## Synthetic software-smoke checkpoints", "",
                      "These weights only verify the training code path and are ineligible for research claims.", ""])
        for path in synthetic:
            lines.append(f"- `{path.relative_to(ROOT).as_posix()}`; SHA-256 `{sha256(path)}`; synthetic/ineligible")
    lines.extend(["", "This inventory is regenerated when the ZIP is built. Dataset images and trained checkpoint bytes remain outside the compact archive.", ""])
    return "\n".join(lines)


def included_files() -> tuple[list[Path], list[Path]]:
    selected: list[Path] = []
    skipped: list[Path] = []
    for path in PROJECT.rglob("*"):
        if not path.is_file() or path == ARCHIVE or path == CHECKSUM:
            continue
        relative = path.relative_to(PROJECT)
        parts = {part.casefold() for part in relative.parts}
        if "backups" in parts or "__pycache__" in parts or ".git" in parts or "datasets" in parts or "data" in parts or "checkpoints" in parts:
            continue
        suffix = path.suffix.casefold()
        allowed = suffix in TEXT_SUFFIXES
        if suffix == ".png":
            allowed = relative.parts[:2] in {("results", "synthetic_smoke"), ("results", "phase28")}
        # Keep all model weights outside the review ZIP, including historical
        # synthetic smoke weights. Their code and compact metrics are enough to
        # review the workflow without inflating the archive with binaries.
        if suffix == ".pt":
            allowed = False
        if not allowed:
            continue
        if path.stat().st_size > MAX_FILE_BYTES:
            skipped.append(path)
            continue
        selected.append(path)
    selected.extend(path for path in APP_FILES if path.is_file())
    selected.extend(path for path in (
        PROJECT / "data" / "phase28_openimages" / "dataset_inventory.json",
        PROJECT / "data" / "phase28_openimages" / "dataset_manifest.jsonl",
        PROJECT / "data" / "phase28_openimages" / "processed" / "dataset_metadata.json",
        ROOT / "research" / "TAVCI_PILOT_DATASET_MANIFEST.jsonl",
    ) if path.is_file())
    return sorted(set(selected)), skipped


def main() -> int:
    # Inventory and contents are regenerated before packaging, so hashes describe
    # exactly the small smoke checkpoints included in the archive.
    (PROJECT / "CHECKPOINT_INVENTORY.md").write_text(inventory_text(), encoding="utf-8")
    files, skipped = included_files()
    names = [path.relative_to(ROOT).as_posix() for path in files]
    lines = ["# Archive contents", "", "This review archive contains the Phase 28 source, notebooks, metadata-only dataset provenance, tests, reports, and compact metrics/plots.",
             "It excludes downloaded image bytes, model checkpoints, caches, and large raw metadata files. The notebooks can reacquire metadata and a selected image subset.", "",
             "## Included files", ""]
    lines.extend(f"- `{name}`" for name in names)
    lines.extend(["", "## Large files left out", ""])
    if skipped:
        lines.extend(f"- `{path.relative_to(ROOT).as_posix()}` ({path.stat().st_size} bytes)" for path in skipped)
    else:
        lines.append("None.")
    (PROJECT / "ARCHIVE_CONTENTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    files, _ = included_files()
    # The contents file was created after the first scan; ensure both generated
    # inventory documents are in the final archive.
    files = sorted(set(files + [PROJECT / "ARCHIVE_CONTENTS.md", PROJECT / "CHECKPOINT_INVENTORY.md"]))
    ARCHIVE.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(ARCHIVE, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in files:
            archive.write(path, path.relative_to(ROOT).as_posix())
    with zipfile.ZipFile(ARCHIVE, "r") as archive:
        corrupt = archive.testzip()
        if corrupt:
            raise RuntimeError(f"ZIP verification failed at {corrupt}")
        names = archive.namelist()
        if any("backups/" in name or "__pycache__/" in name or name.endswith(".pyc") for name in names):
            raise RuntimeError("ZIP privacy filter allowed a backup or cache file")
        if not any(name.endswith("REPORT.md") for name in names):
            raise RuntimeError("review report is missing from ZIP")
        if any("/images/" in name or name.endswith(".pt") or name.endswith(".safetensors") for name in names):
            raise RuntimeError("review ZIP contains image or checkpoint payloads")
    digest = sha256(ARCHIVE)
    CHECKSUM.write_text(f"{digest}  {ARCHIVE.name}\n", encoding="ascii")
    recorded = CHECKSUM.read_text(encoding="ascii").split()[0]
    if recorded != sha256(ARCHIVE):
        raise RuntimeError("SHA-256 sidecar verification failed")
    print(f"archive={ARCHIVE}")
    print(f"files={len(files)} bytes={ARCHIVE.stat().st_size}")
    print(f"sha256={digest}")
    print(f"zip_integrity=passed; sha256_recheck=passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
