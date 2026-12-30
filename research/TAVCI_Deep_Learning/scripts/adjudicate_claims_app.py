"""Visual resolution UI for unresolved, partial, or disputed claim reviews."""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

import streamlit as st
from PIL import Image


parser = argparse.ArgumentParser(add_help=False)
parser.add_argument("--audit", type=Path, default=Path(os.environ.get("TAVCI_REVIEW_AUDIT", "review_audit.json")))
parser.add_argument("--image-root", type=Path, default=Path(os.environ.get("TAVCI_REVIEW_IMAGE_ROOT", ".")))
parser.add_argument("--output", type=Path, default=Path(os.environ.get("TAVCI_ADJUDICATION_OUTPUT", "adjudicated_labels.csv")))
ARGS, _ = parser.parse_known_args()
st.set_page_config(page_title="TAVCI claim adjudication", layout="wide")
st.title("TAVCI visual adjudication")
st.caption("Resolve disagreements from the original image. Individual reviewer identities and CRN scores are hidden.")
if not ARGS.audit.is_file():
    st.error(f"Adjudication audit not found: {ARGS.audit}"); st.stop()

audit = json.loads(ARGS.audit.read_text(encoding="utf-8"))
records = [row for row in audit.get("records", []) if row.get("label_source") != "human_consensus"]
if not ARGS.output.exists():
    ARGS.output.parent.mkdir(parents=True, exist_ok=True)
    with ARGS.output.open("w", newline="", encoding="utf-8") as stream:
        csv.writer(stream).writerow(["source_image_id", "claim_id", "label", "label_source", "adjudicator_id", "rationale"])
with ARGS.output.open(newline="", encoding="utf-8-sig") as stream:
    resolved = {(row["source_image_id"], row["claim_id"]) for row in csv.DictReader(stream)}
pending = [row for row in records if (str(row["source_image_id"]), str(row["claim_id"])) not in resolved]
st.progress((len(records) - len(pending)) / max(1, len(records)), text=f"{len(records)-len(pending)} / {len(records)} unresolved cases adjudicated")
if not pending:
    st.success("All unresolved cases are adjudicated."); st.stop()
row = pending[0]
image_path = (ARGS.image_root.resolve() / str(row.get("image_path", ""))).resolve()
if ARGS.image_root.resolve() not in image_path.parents or not image_path.is_file():
    st.error(f"Original image is missing: {image_path}"); st.stop()
left, right = st.columns([1, 1])
with left:
    with Image.open(image_path) as opened:
        st.image(opened.copy(), caption="Original image", use_container_width=True)
with right:
    st.markdown("#### Claim")
    st.write(row.get("claim_text") or "(claim text missing from feature export)")
    st.markdown("#### Independent review notes")
    for review in row.get("reviews", []):
        st.write({"label": review.get("label"), "evidence": review.get("evidence_description"),
                  "region": review.get("evidence_region_xyxy_normalized"), "notes": review.get("notes")})
    st.caption(f"{len(records) - len(pending) + 1} of {len(records)} disputed or unresolved claims")
    adjudicator = st.text_input("Adjudicator ID")
    label = st.radio("Final judgment", ["correct", "incorrect", "partial", "uncertain", "not_assessable"],
                     format_func=lambda value: {"correct": "Correct", "incorrect": "Incorrect", "partial": "Partial",
                                                "uncertain": "Uncertain", "not_assessable": "Not assessable"}[value],
                     key=f"adjudication_{row['source_image_id']}_{row['claim_id']}")
    rationale = st.text_area("Adjudication rationale")
    if st.button("Save adjudication and continue", type="primary", disabled=not adjudicator.strip()):
        with ARGS.output.open("a", newline="", encoding="utf-8") as stream:
            csv.writer(stream).writerow([row["source_image_id"], row["claim_id"], label,
                "expert_review" if label in {"correct", "incorrect"} else "human_adjudicated_unresolved",
                adjudicator.strip(), rationale.strip()])
        st.rerun()
