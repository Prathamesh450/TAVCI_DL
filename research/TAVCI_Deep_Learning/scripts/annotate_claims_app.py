"""Small blinded Streamlit app for independent visual claim review."""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import uuid
from pathlib import Path

import streamlit as st
from PIL import Image


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--batch", type=Path, default=Path(os.environ.get("TAVCI_REVIEW_BATCH", "review_batch.jsonl")))
    parser.add_argument("--output", type=Path, default=Path(os.environ.get("TAVCI_REVIEW_OUTPUT", "review_labels.csv")))
    args, _ = parser.parse_known_args()
    return args


ARGS = parse_args()
st.set_page_config(page_title="TAVCI blinded claim review", layout="wide")
st.title("TAVCI claim review")
st.caption("Review the original image and the atomic claim. The app hides system priorities and other reviewers’ labels.")

if not ARGS.batch.is_file():
    st.error(f"Review batch not found: {ARGS.batch}")
    st.stop()

rows = [json.loads(line) for line in ARGS.batch.read_text(encoding="utf-8").splitlines() if line.strip()]
if not rows:
    st.error("This review batch is empty.")
    st.stop()
if not ARGS.output.exists():
    ARGS.output.parent.mkdir(parents=True, exist_ok=True)
    with ARGS.output.open("w", newline="", encoding="utf-8") as stream:
        csv.writer(stream).writerow(["source_image_id", "claim_id", "label", "annotator_id", "evidence_description",
                                    "evidence_region_xyxy_normalized", "confidence", "reviewed_at_utc", "notes"])

with ARGS.output.open(newline="", encoding="utf-8-sig") as stream:
    saved = {(row["source_image_id"], row["claim_id"]): row for row in csv.DictReader(stream)}
pending = [row for row in rows if (str(row["source_image_id"]), str(row["claim_id"])) not in saved]
if "reviewer_id" not in st.session_state:
    st.session_state.reviewer_id = ""
reviewer_id = st.text_input("Reviewer ID", value=st.session_state.reviewer_id, key="reviewer_id_input")
if not reviewer_id.strip():
    st.info("Enter your reviewer ID to begin.")
    st.stop()
st.session_state.reviewer_id = reviewer_id.strip()

st.progress((len(rows) - len(pending)) / max(len(rows), 1), text=f"{len(rows) - len(pending)} / {len(rows)} reviewed")
if not pending:
    st.success("This batch is complete.")
    st.download_button("Download your labels CSV", ARGS.output.read_bytes(), ARGS.output.name, "text/csv")
    st.stop()

row = pending[0]
row_key = f"{row['source_image_id']}:{row['claim_id']}"
widget_key = str(abs(hash((str(ARGS.batch.resolve()), row_key))))
label_key = f"review_label_{widget_key}"
st.session_state.setdefault(label_key, "uncertain")
left, right = st.columns([1, 1])
with left:
    with Image.open(row["review_image_path"]) as image:
        st.image(image.copy(), caption="Original image", use_container_width=True)
with right:
    st.markdown("#### Claim")
    st.write(row.get("claim_text") or "(empty claim)")
    st.caption(f"{len(rows) - len(pending) + 1} of {len(rows)} claims reviewed in this batch")
    st.markdown("**Select a judgment**")
    label_buttons = st.columns(5)
    choices = (("correct", "Correct"), ("incorrect", "Incorrect"), ("uncertain", "Uncertain"),
               ("partial", "Partial"), ("not_assessable", "Not assessable"))
    for column, (value, title) in zip(label_buttons, choices):
        column.button(title, key=f"button_{widget_key}_{value}", type="primary" if st.session_state[label_key] == value else "secondary",
                      on_click=lambda selected=value: st.session_state.__setitem__(label_key, selected))
    st.caption(f"Selected: {st.session_state[label_key]}")
    evidence = st.text_area("Visible evidence (short note)", key=f"evidence_{widget_key}")
    region = st.text_input("Optional normalized region x1,y1,x2,y2", key=f"region_{widget_key}")
    confidence = st.slider("Confidence", 0.0, 1.0, 0.5, 0.05, key=f"confidence_{widget_key}")
    notes = st.text_area("Notes", key=f"notes_{widget_key}")
    st.caption("Each saved review is written immediately. Reopen this batch with the same output file to resume.")

    if st.button("Save review and continue", type="primary"):
        import datetime as dt
        with ARGS.output.open("a", newline="", encoding="utf-8") as stream:
            csv.writer(stream).writerow([row["source_image_id"], row["claim_id"], st.session_state[label_key], st.session_state.reviewer_id,
                evidence.strip(), region.strip(), confidence, dt.datetime.now(dt.timezone.utc).isoformat(), notes.strip()])
        st.rerun()

