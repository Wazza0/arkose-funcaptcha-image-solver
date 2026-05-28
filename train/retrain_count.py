"""Verdict-grounded retraining. Reads data/labeled/, fine-tunes the current
checkpoint, optionally rejects regressions. Run on a cron.

  python retrain_count.py --current models/count_grid_v1.pt \
                          --target-model models/prompt_digit_v1.pt \
                          --out models/count_grid_v2.pt --reject-regression

See docs/methodology.md.
"""
from __future__ import annotations

import argparse
import random
import shutil
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "solver"))
from models import resnet18_head, TargetCNN  # noqa: E402

NUM_CLASSES = 5
IMG = 160
CELL_PX = 200

TRAIN_TF = transforms.Compose([
    transforms.Resize((IMG + 16, IMG + 16)),
    transforms.RandomCrop(IMG),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.15),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])
EVAL_TF = transforms.Compose([
    transforms.Resize((IMG, IMG)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])
TARGET_TF = transforms.Compose([
    transforms.Grayscale(),
    transforms.Resize((96, 96)),
    transforms.ToTensor(),
])


def slice_cells(composite_path: Path) -> list[Image.Image] | None:
    img = Image.open(composite_path).convert("RGB")
    w, h = img.size
    if w % CELL_PX != 0 or h < CELL_PX:
        return None
    n = w // CELL_PX
    if n != 6:
        return None
    return [img.crop((i * CELL_PX, 0, (i + 1) * CELL_PX, CELL_PX)) for i in range(n)]


def read_target(composite_path: Path, target_model: nn.Module) -> int | None:
    img = Image.open(composite_path).convert("RGB")
    w, h = img.size
    panel = img.crop((0, CELL_PX, w, h))
    digit = panel.crop((0, 0, max(1, panel.width // 9), panel.height))
    x = TARGET_TF(digit).unsqueeze(0)
    with torch.no_grad():
        probs = F.softmax(target_model(x), dim=-1).squeeze(0)
    return int(probs.argmax().item()) + 1


def build_pairs(labeled_dir: Path, target_model: nn.Module):
    """One (cell, count) pair per correct solve."""
    pairs: list[tuple[Image.Image, int]] = []
    for cell_dir in (labeled_dir / "count").iterdir():
        if not cell_dir.is_dir() or cell_dir.name == "wrong":
            continue
        try:
            cell_idx = int(cell_dir.name)
        except ValueError:
            continue
        for img_path in cell_dir.glob("*.png"):
            cells = slice_cells(img_path)
            if cells is None:
                continue
            target = read_target(img_path, target_model)
            if target is None or not (1 <= target <= NUM_CLASSES):
                continue
            pairs.append((cells[cell_idx], target - 1))
    return pairs


class PairDataset(Dataset):
    def __init__(self, pairs, train: bool):
        self.pairs = pairs
        self.tf = TRAIN_TF if train else EVAL_TF

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, i):
        img, label = self.pairs[i]
        return self.tf(img), label


def evaluate(model, pairs, device) -> float:
    model.eval()
    if not pairs:
        return 0.0
    dl = DataLoader(PairDataset(pairs, False), batch_size=64, num_workers=2)
    ok = total = 0
    with torch.no_grad():
        for x, y in dl:
            x, y = x.to(device), y.to(device)
            pred = model(x).argmax(dim=-1)
            ok += int((pred == y).sum().item())
            total += y.numel()
    return ok / max(1, total)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labeled", default="../data/labeled")
    ap.add_argument("--current", required=True, help="current best checkpoint")
    ap.add_argument("--target-model", required=True, help="prompt-digit checkpoint")
    ap.add_argument("--out", required=True, help="output checkpoint path")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--min-pairs", type=int, default=200)
    ap.add_argument("--reject-regression", action="store_true",
                    help="refuse to write a checkpoint worse than current")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    target_model = TargetCNN()
    target_model.load_state_dict(torch.load(args.target_model, map_location="cpu", weights_only=True))
    target_model.eval()

    pairs = build_pairs(Path(args.labeled), target_model)
    print(f"built {len(pairs)} verdict-grounded pairs")
    if len(pairs) < args.min_pairs:
        print(f"below minimum {args.min_pairs}; skipping retrain")
        return 0

    rng = random.Random(0)
    rng.shuffle(pairs)
    n_val = int(len(pairs) * args.val_frac)
    val_pairs, train_pairs = pairs[:n_val], pairs[n_val:]

    model = resnet18_head(NUM_CLASSES).to(device)
    model.load_state_dict(torch.load(args.current, map_location="cpu", weights_only=True))

    baseline_acc = evaluate(model, val_pairs, device)
    print(f"baseline val acc on new data = {baseline_acc:.3f}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)
    dl = DataLoader(PairDataset(train_pairs, True), batch_size=32, shuffle=True, num_workers=2)

    best_acc = baseline_acc
    best_state = {k: v.clone() for k, v in model.state_dict().items()}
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
        acc = evaluate(model, val_pairs, device)
        print(f"epoch {epoch}  loss={running/len(dl):.4f}  val_acc={acc:.3f}")
        if acc > best_acc:
            best_acc = acc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    if args.reject_regression and best_acc < baseline_acc:
        print(f"REJECT: best_acc {best_acc:.3f} < baseline {baseline_acc:.3f}")
        return 1

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    torch.save(best_state, tmp)
    shutil.move(str(tmp), str(out_path))  # atomic on POSIX
    print(f"wrote {out_path}  (acc {best_acc:.3f}, +{best_acc - baseline_acc:+.3f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
