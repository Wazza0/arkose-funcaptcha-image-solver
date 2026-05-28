"""Synthetic puzzles so you can train something without a dataset.

  python build_data.py --out datasets/synthetic --rounds 800
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


CELL_PX = 200
PANEL_PX = 200
N_CELLS = 6
COUNTS = (1, 2, 3, 4, 5)


def _draw_panel(img: Image.Image, target: int) -> None:
    d = ImageDraw.Draw(img)
    w, h = img.size
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", 140)
    except (OSError, IOError):
        font = ImageFont.load_default()
    bbox = d.textbbox((0, 0), str(target), font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    d.text(((w // 9 - tw) // 2 + 5, (h - th) // 2 - 10), str(target), font=font, fill=(220, 220, 220))


def _draw_cell(img: Image.Image, count: int, rng: random.Random) -> None:
    d = ImageDraw.Draw(img)
    w, h = img.size
    placed: list[tuple[int, int, int]] = []
    attempts = 0
    while len(placed) < count and attempts < 200:
        attempts += 1
        r = rng.randint(15, 28)
        cx = rng.randint(r + 10, w - r - 10)
        cy = rng.randint(r + 10, h - r - 10)
        if any((cx - x) ** 2 + (cy - y) ** 2 < (r + rr + 6) ** 2 for x, y, rr in placed):
            continue
        placed.append((cx, cy, r))
        col = (rng.randint(60, 220), rng.randint(60, 220), rng.randint(60, 220))
        d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=col, outline=(20, 20, 20), width=2)


def make_round(round_id: str, out: Path, rng: random.Random) -> dict:
    target = rng.choice(COUNTS)
    counts = [target] + [rng.choice([c for c in COUNTS if c != target]) for _ in range(N_CELLS - 1)]
    rng.shuffle(counts)
    answer = counts.index(target)

    d = out / round_id
    d.mkdir(parents=True, exist_ok=True)
    for i, c in enumerate(counts):
        cell = Image.new("RGB", (CELL_PX, CELL_PX), (35, 35, 40))
        _draw_cell(cell, c, rng)
        cell.save(d / f"cell_{i}.jpg", quality=92)

    # Also dump a composite preview (handy for debugging the pipeline).
    composite = Image.new("RGB", (CELL_PX * N_CELLS, CELL_PX + PANEL_PX), (35, 35, 40))
    for i in range(N_CELLS):
        composite.paste(Image.open(d / f"cell_{i}.jpg"), (i * CELL_PX, 0))
    panel = Image.new("RGB", (CELL_PX * N_CELLS, PANEL_PX), (20, 20, 25))
    _draw_panel(panel, target)
    composite.paste(panel, (0, CELL_PX))
    composite.save(d / "composite.png")

    return {"round": round_id, "target": target, "counts": counts, "answer": answer}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--rounds", type=int, default=800)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out = Path(args.out)
    raw = out / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    entries = []
    for i in range(args.rounds):
        rid = f"r{i:05d}"
        entries.append(make_round(rid, raw, rng))
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{args.rounds}")

    pseudo_path = out / "pseudo_labels.json"
    pseudo_path.write_text(json.dumps(entries, indent=2))
    print(f"wrote {args.rounds} rounds to {raw}")
    print(f"wrote {pseudo_path}")


if __name__ == "__main__":
    main()
