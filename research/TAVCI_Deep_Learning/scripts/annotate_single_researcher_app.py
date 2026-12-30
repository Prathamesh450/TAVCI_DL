"""Blinded, resumable Phase 29 solo claim review with numeric hotkeys."""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components
from PIL import Image


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--batch", type=Path, default=Path(os.environ.get("TAVCI_REVIEW_BATCH", "review_batch.jsonl")))
    parser.add_argument("--output", type=Path, default=Path(os.environ.get("TAVCI_REVIEW_OUTPUT", "phase29_annotations.jsonl")))
    args, _ = parser.parse_known_args()
    return args


ARGS = parse_args()
PROTOCOL = "tavci-phase29-single-researcher-v1"
LABELS = (("correct", "1 Correct"), ("incorrect", "2 Incorrect"),
          ("uncertain", "3 Uncertain"), ("not_assessable", "4 Not assessable"))
st.set_page_config(page_title="TAVCI Phase 29 solo review", layout="wide")
st.title("Phase 29 claim review")
st.caption("Review the original image and one claim. Model scores and automated rankings are hidden. Number keys 1–4 save the judgment and advance.")

if not ARGS.batch.is_file():
    st.error(f"Review batch not found: {ARGS.batch}")
    st.stop()
rows = [json.loads(line) for line in ARGS.batch.read_text(encoding="utf-8").splitlines() if line.strip()]
if not rows:
    st.error("This review batch is empty.")
    st.stop()
required = {"review_item_id", "source_image_id", "claim_id", "claim_text", "review_image_path"}
if any(not required.issubset(row) for row in rows):
    st.error("Review batch is missing a required blinded claim or image field.")
    st.stop()

ARGS.output.parent.mkdir(parents=True, exist_ok=True)
if not ARGS.output.exists():
    ARGS.output.write_text("", encoding="utf-8")


def load_saved() -> dict[str, dict]:
    saved: dict[str, dict] = {}
    for line in ARGS.output.read_text(encoding="utf-8").splitlines():
        if line.strip():
            item = json.loads(line)
            saved[str(item["review_item_id"])] = item
    return saved


def persist(saved: dict[str, dict]) -> None:
    ordered = [saved[row["review_item_id"]] for row in rows if row["review_item_id"] in saved]
    temporary = ARGS.output.with_name(ARGS.output.name + ".tmp")
    temporary.write_text("".join(json.dumps(item, ensure_ascii=False, sort_keys=True) + "\n" for item in ordered),
                         encoding="utf-8")
    temporary.replace(ARGS.output)


saved = load_saved()
if "solo_annotator_id" not in st.session_state:
    st.session_state.solo_annotator_id = os.environ.get("TAVCI_RESEARCHER_ID", "")
annotator_id = st.text_input("Researcher ID", key="solo_annotator_id")
if not annotator_id.strip():
    st.info("Enter your researcher ID to begin. Your annotations stay in the selected output file.")
    st.stop()

if "solo_review_started" not in st.session_state:
    st.session_state.solo_review_started = dt.datetime.now(dt.timezone.utc).timestamp()
if "solo_review_index" not in st.session_state:
    st.session_state.solo_review_index = next(
        (index for index, row in enumerate(rows) if row["review_item_id"] not in saved), 0)
index = max(0, min(int(st.session_state.solo_review_index), len(rows) - 1))
st.session_state.solo_review_index = index
row = rows[index]
item_id = str(row["review_item_id"])
saved_count = len(saved)
repeat_count = sum(bool(item.get("repeat_parent_review_item_id")) for item in rows)
st.progress(saved_count / max(len(rows), 1), text=f"{saved_count} / {len(rows)} items saved · {repeat_count} repeat checks")
elapsed = max(0.0, dt.datetime.now(dt.timezone.utc).timestamp() - float(st.session_state.solo_review_started))
eta = (elapsed / saved_count * max(0, len(rows) - saved_count)) if saved_count else None
if eta is not None:
    st.caption(f"Elapsed {int(elapsed // 60)}m {int(elapsed % 60)}s · estimated remaining {int(eta // 60)}m {int(eta % 60)}s")

left, right = st.columns([1.15, 1])
with left:
    zoom = st.slider("Image size", 40, 100, 80, 5, key="phase29_image_zoom")
    image_path = Path(row["review_image_path"])
    if not image_path.is_file():
        st.error(f"Review image is missing: {image_path}")
        st.stop()
    with Image.open(image_path) as opened:
        st.image(opened.copy(), caption=f"Original image · {row['source_image_id']}", width=int(zoom * 8))
with right:
    st.markdown(f"### Claim {index + 1} of {len(rows)}")
    st.markdown(f"**{row['claim_text']}**")
    current = saved.get(item_id)
    if row.get("repeat_parent_review_item_id"):
        st.info("Repeat consistency check. Judge this claim again from the image without checking its earlier label.")
    if current:
        st.caption(f"Saved label: **{current['label']}** · click another judgment to correct it.")
    st.text_area("Visible evidence or short rationale (optional)",
                 value=str(current.get("evidence_description", "") if current else ""), key=f"evidence_{item_id}")
    st.text_area("Notes (optional)", value=str(current.get("notes", "") if current else ""), key=f"notes_{item_id}")

    def save_and_advance(label: str) -> None:
        saved[item_id] = {
            "protocol_version": PROTOCOL, "review_item_id": item_id,
            "repeat_parent_review_item_id": row.get("repeat_parent_review_item_id"),
            "source_image_id": str(row["source_image_id"]), "claim_id": str(row["claim_id"]),
            "image_family": str(row.get("image_family") or row["source_image_id"]),
            "label": label, "label_source": "human_single_researcher_phase29",
            "annotator_id": annotator_id.strip(),
            "evidence_description": str(st.session_state.get(f"evidence_{item_id}", "")).strip(),
            "notes": str(st.session_state.get(f"notes_{item_id}", "")).strip(),
            "reviewed_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        }
        persist(saved)
        st.session_state.solo_review_index = min(index + 1, len(rows) - 1)

    button_columns = st.columns(2)
    for column, (label, title) in zip(button_columns * 2, LABELS):
        column.button(title, key=f"phase29_label_{item_id}_{label}", type="primary" if current and current.get("label") == label else "secondary",
                      on_click=save_and_advance, args=(label,), use_container_width=True)

    components.html("""<script>
    (() => {
      try {
        const parent = window.parent;
        if (parent.__tavciPhase29SoloHotkeys) return;
        parent.__tavciPhase29SoloHotkeys = true;
        parent.document.addEventListener('keydown', (event) => {
          if (!['1','2','3','4'].includes(event.key) || event.altKey || event.ctrlKey || event.metaKey) return;
          const target = event.target;
          if (target && (target.tagName === 'INPUT' || target.tagName === 'TEXTAREA' || target.isContentEditable)) return;
          const prefix = event.key + ' ';
          const button = [...parent.document.querySelectorAll('button')].find((node) => node.innerText.trim().startsWith(prefix));
          if (button) { event.preventDefault(); button.click(); }
        }, true);
      } catch (_) { /* Buttons remain available if the host browser restricts component access. */ }
    })();
    </script>""", height=0, width=0)

nav_left, nav_mid, nav_right = st.columns(3)
if nav_left.button("← Previous", disabled=index == 0, use_container_width=True):
    st.session_state.solo_review_index = max(0, index - 1)
    st.rerun()
if nav_mid.button("Jump to first unsaved", use_container_width=True):
    st.session_state.solo_review_index = next(
        (i for i, item in enumerate(rows) if item["review_item_id"] not in saved), len(rows) - 1)
    st.rerun()
if nav_right.button("Next →", disabled=index >= len(rows) - 1, use_container_width=True):
    st.session_state.solo_review_index = min(len(rows) - 1, index + 1)
    st.rerun()

if len(saved) == len(rows):
    st.success("All batch items have a saved label. Use Previous to correct any item; corrections overwrite that item and persist immediately.")

if saved:
    csv_columns = ["source_image_id", "claim_id", "label", "label_source", "annotator_id",
                   "evidence_description", "reviewed_at_utc", "review_item_id", "repeat_parent_review_item_id"]
    import io
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=csv_columns, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(saved.values())
    st.download_button("Export saved labels CSV", buffer.getvalue().encode("utf-8"),
                       "phase29_single_researcher_labels.csv", "text/csv")
