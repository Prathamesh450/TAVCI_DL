"""Fine-tuning preparation that is safe to ship before any training: dataset validation and the *baseline gate*.

No fine-tuning has been run. ``baseline_gate`` refuses to allow training until (a) a real-inference smoke test and a real-inference
category evaluation exist, and (b) the user has recorded enough *confirmed* failure cases in ``docs/FAILURE_CASES.md`` to say what
a fine-tune should fix. Without that, a fine-tune would be optimising against an unmeasured target.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

REQUIRED_FIELDS = ("image", "messages")


def validate_jsonl(path: Path, image_root: Path, max_report: int = 20) -> Dict[str, Any]:
    """Each line: {"image": "<relative path>", "messages": [{"role": "user"|"assistant", "content": "<text>"}, ...], "source": "<provenance>"}.
    Checks structure, image existence, alternating roles, non-empty assistant text, duplicate images; reports (never fixes)."""
    problems: List[str] = []
    n = 0
    seen = set()
    if not Path(path).exists():
        return {"records": 0, "problems": [f"dataset file not found: {path}"], "n_problems": 1, "ok": False}
    for i, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        n += 1
        try:
            rec = json.loads(line)
        except json.JSONDecodeError as e:
            problems.append(f"line {i}: invalid JSON ({e.msg})")
            continue
        for f in REQUIRED_FIELDS:
            if f not in rec:
                problems.append(f"line {i}: missing '{f}'")
        if "image" in rec:
            p = Path(image_root) / rec["image"]
            if not p.exists():
                problems.append(f"line {i}: image not found: {rec['image']}")
            if rec["image"] in seen:
                problems.append(f"line {i}: duplicate image {rec['image']}")
            seen.add(rec["image"])
        msgs = rec.get("messages") or []
        roles = [m.get("role") for m in msgs]
        if not msgs or roles[0] != "user" or roles[-1] != "assistant" or any(a == b for a, b in zip(roles, roles[1:])):
            problems.append(f"line {i}: messages must alternate user/assistant, start with user and end with assistant")
        elif not str(msgs[-1].get("content", "")).strip():
            problems.append(f"line {i}: empty assistant text")
        if not rec.get("source"):
            problems.append(f"line {i}: no 'source' (provenance/licence of the target text is required)")
    return {"records": n, "problems": problems[:max_report], "n_problems": len(problems), "ok": n > 0 and not problems}


def baseline_gate(root: Path, min_failure_cases: int = 5) -> Tuple[bool, List[str]]:
    """(allowed, reasons_not_allowed)."""
    root = Path(root)
    why: List[str] = []

    def kinds(pattern: str) -> List[str]:
        out = []
        for p in root.glob(pattern):
            try:
                out.append(json.loads(p.read_text(encoding="utf-8")).get("result_kind", ""))
            except Exception:  # noqa: BLE001
                pass
        return out

    if "actual_inference" not in kinds("results/smoke/*.json"):
        why.append("no results/smoke/*.json with result_kind='actual_inference' (run scripts/smoke_test_local.py on the GPU first)")
    if "actual_inference" not in kinds("results/category_eval/*/meta.json"):
        why.append("no results/category_eval/*/meta.json with result_kind='actual_inference' (run scripts/run_category_eval.py)")
    fc = root / "docs" / "FAILURE_CASES.md"
    n = len(re.findall(r"^## Case \d+", fc.read_text(encoding="utf-8"), re.M)) if fc.exists() else 0
    if n < min_failure_cases:
        why.append(f"docs/FAILURE_CASES.md has {n} confirmed case(s); need at least {min_failure_cases} to define what a fine-tune should fix")
    return (not why), why
