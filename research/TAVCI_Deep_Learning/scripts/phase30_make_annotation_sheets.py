"""Create blinded visual-only contact sheets for Phase 30 claim review."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=3006)
    parser.add_argument("--per-sheet", type=int, default=6)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.batch.read_text(encoding="utf-8").splitlines() if line.strip()]
    required = {"review_item_id", "source_image_id", "claim_id", "claim_text", "review_image_path"}
    if not rows or any(not required.issubset(row) for row in rows):
        parser.error("batch is empty or missing required fields")
    if args.per_sheet != 6:
        parser.error("this sheet layout is calibrated for six items per sheet")
    order = list(rows)
    random.Random(args.seed).shuffle(order)
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    font = ImageFont.truetype("arial.ttf", 19)
    small = ImageFont.truetype("arial.ttf", 16)
    tile_w, photo_h, text_h = 480, 330, 118
    margin, gap = 20, 14
    sheet_w = margin * 2 + 3 * tile_w + 2 * gap
    sheet_h = margin * 2 + 2 * (photo_h + text_h) + gap
    mapping = []
    for start in range(0, len(order), args.per_sheet):
        sheet_n = start // args.per_sheet + 1
        canvas = Image.new("RGB", (sheet_w, sheet_h), "white")
        draw = ImageDraw.Draw(canvas)
        entries = []
        for local_i, row in enumerate(order[start:start + args.per_sheet]):
            global_i = start + local_i + 1
            col, line = local_i % 3, local_i // 3
            x, y = margin + col * (tile_w + gap), margin + line * (photo_h + text_h + gap)
            image_path = Path(row["review_image_path"])
            if not image_path.is_file():
                parser.error(f"review image is missing for item {row['review_item_id']}")
            with Image.open(image_path) as source:
                photo = ImageOps.contain(source.convert("RGB"), (tile_w, photo_h), method=Image.Resampling.LANCZOS)
            px, py = x + (tile_w - photo.width) // 2, y + (photo_h - photo.height) // 2
            canvas.paste(photo, (px, py))
            draw.rectangle((x, y + photo_h, x + tile_w, y + photo_h + text_h), outline=(150, 150, 150), width=1)
            draw.text((x + 8, y + photo_h + 5), f"Visual item {global_i:03d}", fill="black", font=small)
            claim = str(row["claim_text"])
            words, lines = claim.split(), []
            current = ""
            for word in words:
                candidate = (current + " " + word).strip()
                if draw.textbbox((0, 0), candidate, font=font)[2] <= tile_w - 16:
                    current = candidate
                else:
                    lines.append(current)
                    current = word
            if current:
                lines.append(current)
            for n, text in enumerate(lines[:4]):
                draw.text((x + 8, y + photo_h + 28 + n * 21), text, fill="black", font=font)
            entry = {"visual_item_number": global_i, "sheet_number": sheet_n,
                     "review_item_id": str(row["review_item_id"]),
                     "repeat_parent_review_item_id": row.get("repeat_parent_review_item_id"),
                     "source_image_id": str(row["source_image_id"]), "claim_id": str(row["claim_id"]),
                     "image_family": str(row.get("image_family") or row["source_image_id"]),
                     "claim_text": claim, "review_image_path": str(image_path)}
            entries.append(entry)
            mapping.append(entry)
        sheet_path = out / f"visual_review_{sheet_n:03d}.png"
        canvas.save(sheet_path, optimize=True)
        (out / f"visual_review_{sheet_n:03d}.json").write_text(
            json.dumps(entries, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (out / "review_order_and_mapping.json").write_text(
        json.dumps({"seed": args.seed, "items": mapping}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"items": len(rows), "sheets": (len(rows) + args.per_sheet - 1) // args.per_sheet,
                      "output_dir": str(out), "seed": args.seed}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
