"""Attach label-free, five-view caption object-mention features to RePOPE rows."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.claim_verifier import ClaimExtractor
from src.text_matching import TextMatcher, lemma


VIEWS = ("original", "denoised", "sharpened", "brightness_contrast", "gamma")
FEATURE_NAMES = (
    "caption_object_mention_original",
    "caption_object_mention_fraction",
    "caption_object_mention_transformed_fraction",
    "caption_object_mention_transformed_std",
    "caption_object_mention_any_transformed",
    "caption_object_mention_all_transformed",
    "caption_presence_change_fraction",
    "caption_transformation_only_appearance",
    "caption_disappearance",
    "caption_cross_view_instability",
    "caption_transform_missing",
)
OBJECT_RE = re.compile(r"\b(?:is|are)\s+there\s+(?:a|an|any|the)?\s*(.+?)\s+in\s+the\s+image\b", re.I)
WORD_RE = re.compile(r"[\w']+", re.UNICODE)


def _lemmas(text: str) -> list[str]:
    return [lemma(word.casefold()) for word in WORD_RE.findall(text)]


def object_phrase(question: str) -> str:
    match = OBJECT_RE.search(question)
    if not match:
        raise ValueError(f"cannot extract object phrase from benchmark question: {question!r}")
    return " ".join(match.group(1).strip(" \t?.!").split())


def mentioned(phrase: str, caption: str, extractor: ClaimExtractor, matcher: TextMatcher) -> bool:
    query = _lemmas(phrase)
    caption_words = _lemmas(caption)
    if query and any(caption_words[i:i + len(query)] == query
                     for i in range(max(0, len(caption_words) - len(query) + 1))):
        return True
    try:
        claims = extractor.extract(caption, "original")
    except Exception:
        claims = []
    for claim in claims:
        for candidate in (str(getattr(claim, "value", "") or ""),
                          str(getattr(claim, "subject", "") or "")):
            if candidate and matcher.agreement(phrase, candidate) >= 0.8:
                return True
    return False


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--captions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()

    rows = [json.loads(line) for line in args.manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    caption_rows = [json.loads(line) for line in args.captions.read_text(encoding="utf-8").splitlines() if line.strip()]
    index = defaultdict(dict)
    model_metadata = {}
    for row in caption_rows:
        if str(row.get("view")) not in VIEWS:
            continue
        source_id = str(row["source_image_id"])
        model_id = str(row.get("model_id", ""))
        index[(source_id, model_id)][str(row["view"])] = str(row.get("caption", ""))
        model_metadata[model_id] = {"model_revision": row.get("model_revision"),
                                    "prompt_sha256": row.get("prompt_sha256"),
                                    "deterministic_decode": row.get("deterministic_decode")}
    if len(model_metadata) != 1:
        parser.error(f"expected exactly one consistent caption generator, got {sorted(model_metadata)}")
    model_id = next(iter(model_metadata))
    extractor, matcher = ClaimExtractor(), TextMatcher()
    output = []
    mention_counts = Counter()
    for row in rows:
        key = (str(row["source_image_id"]), model_id)
        captions = index.get(key, {})
        missing = set(VIEWS) - set(captions)
        if missing:
            parser.error(f"caption cache is incomplete for {key[0]}: {sorted(missing)}")
        phrase = object_phrase(str(row["claim_text"]))
        present = {view: float(mentioned(phrase, captions[view], extractor, matcher)) for view in VIEWS}
        transformed = [present[view] for view in VIEWS[1:]]
        fraction = sum(present.values()) / len(VIEWS)
        transformed_fraction = sum(transformed) / len(transformed)
        change_fraction = sum(value != present["original"] for value in transformed) / len(transformed)
        instability = float(change_fraction > 0.0)
        caption_features = {
            "caption_object_mention_original": present["original"],
            "caption_object_mention_fraction": fraction,
            "caption_object_mention_transformed_fraction": transformed_fraction,
            "caption_object_mention_transformed_std": (sum((x - transformed_fraction) ** 2 for x in transformed) / len(transformed)) ** 0.5,
            "caption_object_mention_any_transformed": float(any(transformed)),
            "caption_object_mention_all_transformed": float(all(transformed)),
            "caption_presence_change_fraction": change_fraction,
            "caption_transformation_only_appearance": float(not present["original"] and any(transformed)),
            "caption_disappearance": float(bool(present["original"]) and not all(transformed)),
            "caption_cross_view_instability": instability,
            "caption_transform_missing": 0.0,
        }
        features = {**row["features"], **caption_features}
        output.append({**row, "features": features,
                       "feature_schema": "tavci-phase31-repope-evidence-v1",
                       "caption_view_presence": present,
                       "caption_model_id": model_id,
                       "caption_model_revision": model_metadata[model_id]["model_revision"],
                       "caption_prompt_sha256": model_metadata[model_id]["prompt_sha256"],
                       "caption_generation": "deterministic greedy; same prompt and model for all five views",
                       "transformation_policy": ["original", "denoised", "sharpened", "brightness_contrast", "gamma"],
                       "label_excluded_from_feature_extraction": True})
        for view, value in present.items():
            mention_counts[view] += int(value)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in output),
                           encoding="utf-8")
    digest = hashlib.sha256(args.output.read_bytes()).hexdigest()
    report = {
        "schema": "tavci-phase31-caption-stability-report-v1",
        "source_manifest": str(args.manifest), "source_manifest_rows": len(rows),
        "source_captions": str(args.captions), "caption_rows": len(caption_rows),
        "caption_model_id": model_id, "caption_model_metadata": model_metadata[model_id],
        "views": list(VIEWS), "features_added": list(FEATURE_NAMES),
        "label_leakage": False,
        "mention_counts_by_view": dict(mention_counts),
        "output": str(args.output), "output_sha256": digest,
        "limitations": [
            "The benchmark targets yes/no object existence, not caption-level or broad atomic-claim correctness.",
            "Caption omission is not evidence that an object is absent; mention features are prioritization signals only.",
            "Object mention uses exact lemmatized phrase matching with a claim-matcher fallback; synonym misses remain possible.",
        ],
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
