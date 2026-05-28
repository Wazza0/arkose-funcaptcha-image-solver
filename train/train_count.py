"""First-pass training for the count classifier from pseudo-labels.

Dataset layout:
  datasets/raw/<round_id>/cell_0.jpg .. cell_5.jpg
  pseudo_labels.json: list of {"round": <id>, "target": int, "counts": [int]*6}

  python train_count.py --data datasets/raw --pseudo pseudo_labels.json --epochs 40

See docs/methodology.md for why this trains at 160 and uses a weighted sampler.
"""
from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "solver"))
from models import resnet18_head  # noqa: E402

NUM_CLASSES = 5
IMG = 160

TRAIN_TF = transforms.Compose([
    transforms.Resize((IMG + 16, IMG + 16)),
    transforms.RandomResizedCrop(IMG, scale=(0.85, 1.0), ratio=(0.9, 1.1)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.RandAugment(num_ops=2, magnitude=7),
    transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])
EVAL_TF = transforms.Compose([
    transforms.Resize((IMG, IMG)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def build_dataset(data_root: Path, pseudo_path: Path):
    entries = json.loads(pseudo_path.read_text())
    cell_pairs: list[tuple[Path, int]] = []
    rounds: list[dict] = []

    skip_no_match = skip_bad_target = skip_no_cells = 0
    for e in entries:
        d = data_root / e["round"]
        target = e["target"]
        counts = e["counts"]
        if not (1 <= target <= NUM_CLASSES):
            skip_bad_target += 1
            continue
        if target not in counts:
            skip_no_match += 1
            continue
        cells = sorted(d.glob("cell_*.jpg"))
        if len(cells) != 6:
            skip_no_cells += 1
            continue
        for cp, c in zip(cells, counts):
            if 1 <= c <= NUM_CLASSES:
                cell_pairs.append((cp, c - 1))
        rounds.append({"dir": d, "cells": [str(p) for p in cells],
                       "counts": counts, "target": target,
                       "pseudo_answer": counts.index(target)})

    print(f"loaded {len(rounds)} rounds, {len(cell_pairs)} cells (skipped "
          f"no_match={skip_no_match} bad_target={skip_bad_target} no_cells={skip_no_cells})")
    return cell_pairs, rounds


class CellDataset(Dataset):
    def __init__(self, pairs, train: bool):
        self.pairs = pairs
        self.tf = TRAIN_TF if train else EVAL_TF

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, i):
        path, label = self.pairs[i]
        return self.tf(Image.open(path).convert("RGB")), label


def split(pairs: list, rounds: list, val_frac: float, seed: int):
    """Split at the round boundary so cells from the same round don't leak across splits."""
    rng = random.Random(seed)
    indices = list(range(len(rounds)))
    rng.shuffle(indices)
    n_val = int(len(rounds) * val_frac)
    val_rounds = {rounds[i]["dir"] for i in indices[:n_val]}
    train_pairs = [p for p in pairs if p[0].parent not in val_rounds]
    val_rounds_list = [rounds[i] for i in indices[:n_val]]
    return train_pairs, val_rounds_list


def round_accuracy(model, rounds: list, device) -> float:
    """Round-level eval: pick the cell with max P(count == target), check if it's right."""
    model.eval()
    ok = 0
    for r in rounds:
        cells = [EVAL_TF(Image.open(c).convert("RGB")) for c in r["cells"]]
        batch = torch.stack(cells).to(device)
        with torch.no_grad():
            probs = F.softmax(model(batch), dim=-1).cpu()
        target_idx = max(0, min(r["target"] - 1, probs.shape[1] - 1))
        col = probs[:, target_idx]
        pred = int(col.argmax().item())
        ok += int(pred == r["pseudo_answer"])
    return ok / max(1, len(rounds))


def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    pairs, rounds = build_dataset(Path(args.data), Path(args.pseudo))
    train_pairs, val_rounds = split(pairs, rounds, args.val_frac, args.seed)

    counts = Counter(label for _, label in train_pairs)
    weights = [1.0 / counts[label] for _, label in train_pairs]
    sampler = WeightedRandomSampler(weights, num_samples=len(train_pairs), replacement=True)
    dl = DataLoader(CellDataset(train_pairs, True), batch_size=args.batch,
                    sampler=sampler, num_workers=2)

    model = resnet18_head(NUM_CLASSES).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)

    best_acc = 0.0
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        for x, y in dl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
            running += float(loss.item())
        acc = round_accuracy(model, val_rounds, device)
        print(f"epoch {epoch:3d}  loss={running/len(dl):.4f}  round_acc={acc:.3f}")
        if acc > best_acc:
            best_acc = acc
            torch.save(model.state_dict(), out)
            print(f"  saved best to {out}")
    print(f"done. best round_acc = {best_acc:.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="datasets/raw directory")
    ap.add_argument("--pseudo", required=True, help="pseudo_labels.json")
    ap.add_argument("--out", default="../models/count_grid_v1.pt")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0)
    train(ap.parse_args())
