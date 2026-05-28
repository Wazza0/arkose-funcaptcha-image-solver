"""Single entry point. Pass a composite frame and a game name, get back the cell to click.

    from solver import solve, load_models
    models = load_models("./models")
    result = solve("frame.png", game="rockstack", models=models)
"""
from __future__ import annotations

import argparse
import base64
import io
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from .models import TargetCNN, resnet18_head

CELL_PX = 200
PANEL_PX = 200
FRAME_H = CELL_PX + PANEL_PX

NORMALIZE = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])
# Must match the training resolution. See docs/methodology.md.
COUNT_TF = transforms.Compose([transforms.Resize((160, 160)), NORMALIZE])
TARGET_TF = transforms.Compose([
    transforms.Grayscale(),
    transforms.Resize((96, 96)),
    transforms.ToTensor(),
])


def load_models(models_dir: str | Path) -> dict:
    d = Path(models_dir)
    out: dict = {}

    for name in ("rockcount_v5.pt", "rockcount_v4.pt", "rockcount_v3.pt"):
        p = d / name
        if not p.exists():
            continue
        state = torch.load(p, map_location="cpu", weights_only=True)
        nc = int(state["fc.weight"].shape[0])
        m = resnet18_head(nc)
        m.load_state_dict(state)
        m.eval()
        out["count"] = m
        out["count_nc"] = nc
        break

    tp = d / "target_digit_v1.pt"
    if tp.exists():
        tm = TargetCNN()
        tm.load_state_dict(torch.load(tp, map_location="cpu", weights_only=True))
        tm.eval()
        out["target"] = tm
    return out


def _split(frame: Image.Image) -> tuple[list[Image.Image], Image.Image, int]:
    w, h = frame.size
    if h != FRAME_H or w % CELL_PX != 0:
        raise ValueError(f"frame must be N*{CELL_PX} x {FRAME_H}; got {w}x{h}")
    n = w // CELL_PX
    if not (3 <= n <= 6):
        raise ValueError(f"unexpected cell count: {n}")
    cells = [frame.crop((i * CELL_PX, 0, (i + 1) * CELL_PX, CELL_PX)) for i in range(n)]
    panel = frame.crop((0, CELL_PX, w, FRAME_H))
    return cells, panel, n


@torch.no_grad()
def _read_target(panel: Image.Image, model) -> tuple[int, float]:
    digit = panel.crop((0, 0, max(1, panel.width // 9), panel.height))
    probs = F.softmax(model(TARGET_TF(digit).unsqueeze(0)), dim=-1).squeeze(0)
    idx = int(probs.argmax().item())
    return idx + 1, float(probs[idx])


@torch.no_grad()
def _solve_rockstack(cells, panel, count_model, target_model) -> tuple[int, float]:
    target, _ = _read_target(panel, target_model)
    batch = torch.stack([COUNT_TF(c) for c in cells])
    probs = F.softmax(count_model(batch), dim=-1)
    target_idx = max(0, min(target - 1, probs.shape[1] - 1))
    col = probs[:, target_idx]
    best = int(col.argmax().item())
    return best, float(col[best])


def _solve_orbit(cells, panel) -> tuple[int, float]:
    from . import orbit
    def _b64(img: Image.Image) -> str:
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode()
    out = orbit.solve(_b64(panel), [_b64(c) for c in cells])
    return int(out["answer"]), float(out["confidence"])


def solve(frame, game: str, models: dict | None = None,
          models_dir: str | Path | None = None) -> dict:
    if isinstance(frame, (bytes, bytearray)):
        img = Image.open(io.BytesIO(frame)).convert("RGB")
    elif isinstance(frame, str):
        img = Image.open(frame).convert("RGB")
    else:
        img = frame.convert("RGB")

    if models is None:
        if models_dir is None:
            raise ValueError("pass models or models_dir")
        models = load_models(models_dir)

    game = game.lower().strip()
    cells, panel, n = _split(img)

    if game == "rockstack":
        if n != 6:
            raise ValueError(f"rockstack expects 6 cells, got {n}")
        if "count" not in models or "target" not in models:
            raise RuntimeError("rockstack needs count + target checkpoints in models dir")
        best, conf = _solve_rockstack(cells, panel, models["count"], models["target"])
    elif game == "orbit":
        if n != 5:
            raise ValueError(f"orbit expects 5 cells, got {n}")
        best, conf = _solve_orbit(cells, panel)
    else:
        raise ValueError(f"unknown game {game!r}, expected rockstack or orbit")

    x = best * CELL_PX + CELL_PX // 2
    y = CELL_PX // 2
    return {
        "cell_index": best,
        "click": (x, y),
        "confidence": conf,
        "game": game,
        "n_cells": n,
    }


def _main():
    ap = argparse.ArgumentParser(description="Solve one Arkose composite frame.")
    ap.add_argument("--image", required=True)
    ap.add_argument("--game", required=True, choices=["rockstack", "orbit"])
    ap.add_argument("--models", required=True)
    args = ap.parse_args()
    print(json.dumps(solve(args.image, args.game, models_dir=args.models), indent=2))


if __name__ == "__main__":
    _main()
