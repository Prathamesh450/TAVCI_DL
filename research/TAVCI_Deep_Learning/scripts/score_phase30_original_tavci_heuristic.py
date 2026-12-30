"""Replay the original TAVCI selector on Phase 29 cached captions and OWLv2 evidence."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.claim_verifier import ClaimExtractor
from src.tavci import align_claims, rank_targeted_claims
from src.text_matching import TextMatcher


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    rows = read_jsonl(args.manifest)
    cache_by_key = {}
    for path in args.cache_dir.glob("*.json"):
        cached = json.loads(path.read_text(encoding="utf-8"))
        cache_by_key[(str(cached["source_image_id"]), str(cached["caption_model_id"]))] = cached
    group_cache: dict[tuple[str, str], dict[str, tuple[float, dict]]] = {}
    matcher = TextMatcher()
    extractor = ClaimExtractor()
    for key in sorted({(str(row["source_image_id"]), str(row["caption_model_id"])) for row in rows}):
        cached = cache_by_key.get(key)
        if cached is None:
            parser.error(f"missing raw caption/evidence cache for {key}")
        captions = cached["captions_by_view"]
        views = ("original", "denoised", "sharpened", "brightness_contrast", "gamma")
        if set(views) - set(captions):
            parser.error(f"cached views are incomplete for {key}")
        claims_by_view = {view: extractor.extract(str(captions[view]), view) for view in views}
        trajectories, _ = align_claims(claims_by_view, matcher)
        original_claims = claims_by_view["original"]
        detections = [SimpleNamespace(label=str(item.get("label", "")),
                                      confidence=float(item.get("confidence", 0.0)))
                      for item in cached.get("detections", [])]
        # The offline collector preserved captions and OWLv2/CLIP features, but no
        # original-image ClaimVerdict records. The historical selector is replayed
        # with an empty verdict list, so all eligible exact claims remain unverified.
        _, pool = rank_targeted_claims(trajectories, [], 2**31 - 1,
                                       detections=detections, matcher=matcher,
                                       original_claims=original_claims, strategy="tavci")
        by_assertion = {str(item["assertion_key"]): item for item in pool}
        by_claim_id = {}
        for feature in cached.get("features", []):
            assertion_key = str(feature.get("assertion_key", ""))
            claim_id = str(feature["claim_id"])
            # Verify cached claim IDs use the same versioned feature identity.
            expected = hashlib.sha256(f"{key[1]}|{assertion_key}".encode("utf-8")).hexdigest()[:20]
            if expected != claim_id:
                parser.error(f"cached claim identity mismatch for {key}, {claim_id}")
            item = by_assertion.get(assertion_key)
            by_claim_id[claim_id] = (float(item["heuristic_priority"]),
                                     dict(item.get("priority_components", {}))) if item else (0.0, {})
        group_cache[key] = by_claim_id

    output_rows = []
    matched = 0
    for row in rows:
        key = (str(row["source_image_id"]), str(row["caption_model_id"]))
        score, components = group_cache[key].get(str(row["claim_id"]), (0.0, {}))
        matched += bool(components)
        output_rows.append({**row, "legacy_tavci_priority": score,
                            "legacy_tavci_priority_components": components,
                            "legacy_tavci_priority_reconstructed": True,
                            "legacy_tavci_priority_candidate": bool(components)})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
                                  for row in output_rows), encoding="utf-8")
    report = {"schema": "tavci-phase30-original-heuristic-reconstruction-v1",
              "rows": len(output_rows), "cached_image_model_pairs_replayed": len(group_cache),
              "rows_with_legacy_candidate_score": int(matched), "rows_scored_zero_as_non_candidate": len(rows) - int(matched),
              "implementation": "src.tavci.align_claims + src.tavci.rank_targeted_claims(strategy='tavci')",
              "evidence_inputs": ["cached captions by original and transformed view", "cached OWLv2 detections"],
              "original_verdicts": "not preserved by Phase 29 offline collector; replay used an empty verdict list",
              "scores_are_probabilities": False,
              "interpretation": "faithful replay of the original selector with its available cached evidence; missing verdict state is a limitation"}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
