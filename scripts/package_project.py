#!/usr/bin/env python
"""Create a privacy-safe source ZIP from an explicit project allowlist."""
from __future__ import annotations

import argparse
import json
import re
import zipfile
from pathlib import Path
from typing import Iterable

ROOT = Path(__file__).resolve().parents[1]
ROOT_FILES = {".gitignore", ".env.example", "AI_HANDOFF.md", "README.md", "PROJECT_STATUS.md", "app.py", "config.py", "pytest.ini", "requirements.txt"}
SOURCE_DIRS = {"src", "pages", "scripts", "docs", "tests", "requirements", "schemas", "notebooks"}
RESULT_DIRS = {"enhancement_analysis", "human_baseline", "human_chair_baseline", "smoke", "STUB_plumbing_check"}
ALLOWED_CONFIGS = {"configs/models.example.json", "configs/gguf_models.example.json", "configs/tavci_ablation.example.json", "configs/tavci_images.example.jsonl"}
ALLOWED_SAMPLE_FILES = {"assets/samples/synthetic_scene.png"}
ALLOWED_RESULT_TEXT_SUFFIXES = {".json", ".jsonl", ".csv", ".md", ".txt"}
ALLOWED_RESULT_FIGURES = {
    "results/enhancement_analysis/enhancement_effects.png",
    "results/STUB_plumbing_check/figures/ablation.png",
    "results/STUB_plumbing_check/figures/metrics_comparison.png",
    "results/STUB_plumbing_check/figures/processing_time.png",
    "results/STUB_plumbing_check/figures/selection_distribution.png",
}
SKIP_DIRS = {".git", ".pytest_cache", "__pycache__", ".venv", "venv", "node_modules", "hf_cache", "huggingface", "dist", ".hf_cache"}
SKIP_SUFFIXES = {".pyc", ".safetensors", ".pt", ".pth", ".bin", ".key", ".pem", ".p12"}
SECRET_PATTERNS = [
    re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    re.compile(r"\b(?:sk-[A-Za-z0-9_-]{20,}|hf_[A-Za-z0-9]{20,}|gh[pousr]_[A-Za-z0-9]{20,})\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
]
SECRET_ASSIGNMENT = re.compile(r"(?i)\b(api[_-]?key|token|secret|password)\s*[:=]\s*[\"'][A-Za-z0-9_=-]{20,}[\"']")
LOCAL_PATH = re.compile(r"(?i)(?:[A-Z]:\\Users\\(?!<you>|you(?:\\|$))[^\\\"\s]+(?: [^\\\"\s]+)*\\[^\"\r\n]*|/home/[^/\s]+/[^\"\r\n]*)")


class PackagingSecurityError(RuntimeError):
    """An allowlisted artifact contains a credential or private local path."""


def _allowed(path: Path, rel: str) -> bool:
    parts = Path(rel).parts
    if any(part in SKIP_DIRS or (part.lower().startswith(".env") and not (len(parts) == 1 and part == ".env.example")) for part in parts):
        return False
    if path.suffix.lower() in SKIP_SUFFIXES:
        return False
    return (len(parts) == 1 and parts[0] in ROOT_FILES or
            parts[0] in SOURCE_DIRS or rel in ALLOWED_CONFIGS or rel in ALLOWED_SAMPLE_FILES or
            (len(parts) > 1 and parts[0] == "results" and parts[1] in RESULT_DIRS and
             (path.suffix.lower() in ALLOWED_RESULT_TEXT_SUFFIXES or rel in ALLOWED_RESULT_FIGURES)))


def _scan_text(text: str, rel: str) -> None:
    path_match = LOCAL_PATH.search(text)
    if path_match and not (rel == "scripts/package_project.py" and "LOCAL_PATH = re.compile" in text):
        raise PackagingSecurityError(f"private absolute path found in allowlisted file: {rel}")
    if any(p.search(text) for p in SECRET_PATTERNS) or SECRET_ASSIGNMENT.search(text):
        raise PackagingSecurityError(f"credential-like value found in allowlisted file: {rel}")


def _sanitize_report(data):
    """Redact machine-local paths in JSON report fields while preserving hashes."""
    if isinstance(data, dict):
        out = {}
        digest = data.get("sha256") or data.get("image_sha256")
        for k, v in data.items():
            if isinstance(v, str) and (k.lower() in {"path", "image", "image_path", "source_path", "input_path"}) and LOCAL_PATH.search(v):
                out[k] = f"image:sha256:{digest}" if digest else "[local image path redacted]"
            else:
                out[k] = _sanitize_report(v)
        return out
    if isinstance(data, list):
        return [_sanitize_report(v) for v in data]
    if isinstance(data, str):
        return LOCAL_PATH.sub("[local path redacted]", data)
    return data


def _iter_files() -> Iterable[tuple[Path, str]]:
    for path in ROOT.rglob("*"):
        if path.is_file():
            rel = path.relative_to(ROOT).as_posix()
            if _allowed(path, rel):
                yield path, rel


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "dist" / "TAVCI_Phase2C.zip")
    args = parser.parse_args(argv)
    output = args.output if args.output.is_absolute() else ROOT / args.output
    if not (ROOT / "AI_HANDOFF.md").is_file():
        raise FileNotFoundError("AI_HANDOFF.md is required and must be packaged")
    files = list(_iter_files())
    included = []
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path, rel in files:
            raw = path.read_bytes()
            if path.suffix.lower() in {".json", ".jsonl"}:
                if path.suffix.lower() == ".json":
                    try:
                        raw = (json.dumps(_sanitize_report(json.loads(raw.decode("utf-8-sig"))), ensure_ascii=False, indent=2) + "\n").encode("utf-8")
                    except (UnicodeDecodeError, json.JSONDecodeError):
                        pass
                else:
                    lines = []
                    for line in raw.decode("utf-8-sig").splitlines():
                        try: lines.append(json.dumps(_sanitize_report(json.loads(line)), ensure_ascii=False))
                        except json.JSONDecodeError: lines.append(line)
                    raw = ("\n".join(lines) + "\n").encode("utf-8")
            try:
                text = raw.decode("utf-8")
            except UnicodeDecodeError:
                text = ""
            _scan_text(text, rel)
            archive.writestr(f"{ROOT.name}/{rel}", raw)
            included.append(rel)
    with zipfile.ZipFile(output) as archive:
        bad = archive.testzip()
        if bad:
            raise RuntimeError(f"ZIP integrity check failed at {bad}")
        if not any(name.endswith("/AI_HANDOFF.md") for name in archive.namelist()):
            raise RuntimeError("ZIP is missing canonical AI_HANDOFF.md")
    print(f"Created {output}")
    print(f"Included {len(included)} allowlisted files; {output.stat().st_size:,} bytes")
    print("ZIP integrity and privacy checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
