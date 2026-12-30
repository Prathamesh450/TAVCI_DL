"""Package a compact Phase 29 source/report review and verify its SHA-256."""
from __future__ import annotations

import hashlib
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PROJECT = ROOT / "research" / "TAVCI_Deep_Learning"
ARCHIVE = PROJECT / "TAVCI_PHASE29_SOLO_RESEARCH_REVIEW.zip"
CHECKSUM = Path(str(ARCHIVE) + ".sha256")
TEXT_SUFFIXES = {".py", ".md", ".ipynb", ".json", ".jsonl", ".csv", ".txt"}
MAX_FILE_BYTES = 25 * 1024 * 1024
CURATED_DATA_FILES = (
    PROJECT / "data" / "phase28_openimages" / "dataset_inventory.json",
    PROJECT / "data" / "phase28_openimages" / "dataset_manifest.jsonl",
    PROJECT / "data" / "phase28_openimages" / "processed" / "dataset_metadata.json",
    PROJECT / "data" / "phase29" / "dataset_metadata.json",
    ROOT / "research" / "TAVCI_PILOT_DATASET_MANIFEST.jsonl",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def selected_files() -> tuple[list[Path], list[Path]]:
    included, skipped = [], []
    for path in PROJECT.rglob("*"):
        if not path.is_file() or path in {ARCHIVE, CHECKSUM}:
            continue
        rel = path.relative_to(PROJECT)
        parts = {part.casefold() for part in rel.parts}
        if parts & {"backups", "__pycache__", ".git", "datasets", "data", "checkpoints"}:
            continue
        suffix = path.suffix.casefold()
        allowed = suffix in TEXT_SUFFIXES
        if suffix == ".png" and rel.parts[0].casefold() == "results":
            allowed = True
        if suffix in {".pt", ".pth", ".safetensors", ".bin", ".gguf", ".onnx", ".jpg", ".jpeg", ".webp"}:
            allowed = False
        if not allowed:
            continue
        if path.stat().st_size > MAX_FILE_BYTES:
            skipped.append(path)
            continue
        included.append(path)
    included.extend(path for path in CURATED_DATA_FILES if path.is_file())
    included.extend(path for path in (ROOT / "pages" / "1_Visual_Understanding.py",
                                      ROOT / "src" / "understanding_pipeline.py",
                                      ROOT / "src" / "tavci.py") if path.is_file())
    return sorted(set(included)), sorted(skipped)


def main() -> int:
    required = [PROJECT / "START_HERE.md", PROJECT / "PHASE29_REPORT.md"]
    missing = [path for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("Phase 29 report package is incomplete: " + ", ".join(str(path) for path in missing))
    files, skipped = selected_files()
    names = [path.relative_to(ROOT).as_posix() for path in files]
    inventory = ["# Phase 29 checkpoint inventory", "",
                 "Checkpoint weights are stored outside this source/review ZIP.",
                 "SHA-256 values below identify the local weights; eligibility is metadata only and does not imply useful performance.", ""]
    checkpoint_paths = sorted((PROJECT / "checkpoints").rglob("*.pt")) if (PROJECT / "checkpoints").exists() else []
    if checkpoint_paths:
        inventory.extend(["| Workspace path | Bytes | SHA-256 |", "|---|---:|---|"])
        inventory.extend(f"| `{path.relative_to(ROOT).as_posix()}` | {path.stat().st_size} | `{sha256(path)}` |"
                         for path in checkpoint_paths)
    else:
        inventory.append("No checkpoint files are present in the package directory.")
    (PROJECT / "CHECKPOINT_INVENTORY.md").write_text("\n".join(inventory) + "\n", encoding="utf-8")
    contents = ["# Phase 29 archive contents", "",
                "This ZIP contains source code, scripts, notebooks, reports, compact metrics, and dataset provenance.",
                "It excludes image bytes, raw measurement/claim rows, model weights, local caches, and backup files.", "",
                "## Included files", "", *[f"- `{name}`" for name in names], "", "## Large files left out", ""]
    contents.extend(f"- `{path.relative_to(ROOT).as_posix()}` ({path.stat().st_size} bytes)" for path in skipped)
    if not skipped:
        contents.append("None.")
    (PROJECT / "ARCHIVE_CONTENTS.md").write_text("\n".join(contents) + "\n", encoding="utf-8")
    files, _ = selected_files()
    files = sorted(set(files + [PROJECT / "ARCHIVE_CONTENTS.md", PROJECT / "CHECKPOINT_INVENTORY.md"]))
    with zipfile.ZipFile(ARCHIVE, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in files:
            archive.write(path, path.relative_to(ROOT).as_posix())
    with zipfile.ZipFile(ARCHIVE, "r") as archive:
        bad = archive.testzip()
        if bad:
            raise RuntimeError(f"ZIP integrity check failed at {bad}")
        archive_names = archive.namelist()
        if any("/__pycache__/" in name or name.endswith(".pyc") for name in archive_names):
            raise RuntimeError("review archive contains Python cache files")
        if any("/images/" in name or name.endswith((".pt", ".pth", ".safetensors", ".gguf")) for name in archive_names):
            raise RuntimeError("review archive contains image bytes or model weights")
        for expected in ("START_HERE.md", "PHASE29_REPORT.md", "REPORT.md"):
            if not any(name.endswith(expected) for name in archive_names):
                raise RuntimeError(f"review archive is missing {expected}")
    digest = sha256(ARCHIVE)
    CHECKSUM.write_text(f"{digest}  {ARCHIVE.name}\n", encoding="ascii")
    if CHECKSUM.read_text(encoding="ascii").split()[0] != sha256(ARCHIVE):
        raise RuntimeError("SHA-256 sidecar verification failed")
    print(f"archive={ARCHIVE}")
    print(f"files={len(files)} bytes={ARCHIVE.stat().st_size}")
    print(f"sha256={digest}")
    print("zip_integrity=passed; sha256_recheck=passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
