"""OpenCV pipeline for the orbit variant. See docs/methodology.md for why this
isn't a neural network."""
from __future__ import annotations

import base64
import io

import cv2
import numpy as np
from PIL import Image


def _decode(b64: str) -> np.ndarray:
    return np.array(Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB"))


def _trim_black(img: np.ndarray, threshold: int = 25) -> tuple[np.ndarray, tuple[int, int]]:
    if img.size == 0:
        return img, (0, 0)
    gray = img.mean(axis=-1)
    rows = np.where(gray.max(axis=1) > threshold)[0]
    cols = np.where(gray.max(axis=0) > threshold)[0]
    if rows.size == 0 or cols.size == 0:
        return img, (0, 0)
    return img[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1, :], (int(rows[0]), int(cols[0]))


def _split_prompt(prompt: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    trimmed, _ = _trim_black(prompt)
    h = trimmed.shape[0]
    digit = trimmed[: h // 2 + 5, :, :]
    character = trimmed[h // 2 - 5:, :, :]
    digit, _ = _trim_black(digit)
    character, _ = _trim_black(character)
    return digit, character


def _find_anchor_center(cell_rgb: np.ndarray) -> tuple[int, int]:
    hsv = cv2.cvtColor(cell_rgb, cv2.COLOR_RGB2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    yellow = (h >= 18) & (h <= 40) & (s > 100) & (v > 150)
    if not yellow.any():
        H, _ = cell_rgb.shape[:2]
        return H, 0
    ys, xs = np.where(yellow)
    return int(ys.mean()), int(xs.mean())


def _template_match(needle: np.ndarray, haystack: np.ndarray) -> tuple[int, int, float]:
    """Best match for needle in haystack across several scales. The scale sweep
    is needed because the prompt and the cell render the same icon at different
    sizes."""
    if needle.size == 0 or haystack.size == 0:
        return -1, -1, -1.0
    n_g = cv2.cvtColor(needle, cv2.COLOR_RGB2GRAY).astype(np.float32) if needle.ndim == 3 else needle.astype(np.float32)
    h_g = cv2.cvtColor(haystack, cv2.COLOR_RGB2GRAY).astype(np.float32) if haystack.ndim == 3 else haystack.astype(np.float32)

    best_score = -1.0
    best_loc = (-1, -1)
    best_dims = (1, 1)
    for scale in (0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
        nh = max(4, int(n_g.shape[0] * scale))
        nw = max(4, int(n_g.shape[1] * scale))
        if nh > h_g.shape[0] or nw > h_g.shape[1]:
            continue
        scaled = cv2.resize(n_g, (nw, nh), interpolation=cv2.INTER_AREA)
        res = cv2.matchTemplate(h_g, scaled, cv2.TM_CCOEFF_NORMED)
        _, mv, _, ml = cv2.minMaxLoc(res)
        if mv > best_score:
            best_score = mv
            best_loc = ml
            best_dims = (nh, nw)
    if best_score < 0:
        return -1, -1, -1.0
    cy = best_loc[1] + best_dims[0] // 2
    cx = best_loc[0] + best_dims[1] // 2
    return cy, cx, float(best_score)


def solve(prompt_b64: str, cell_imgs_b64: list[str]) -> dict:
    prompt = _decode(prompt_b64)
    cells = [_decode(c) for c in cell_imgs_b64]
    if not cells:
        return {"answer": 0, "confidence": 0.0, "per_cell_scores": []}

    digit_img, character_img = _split_prompt(prompt)
    if digit_img.size == 0 or character_img.size == 0:
        return {"answer": 0, "confidence": 0.0, "per_cell_scores": [0.0] * len(cells)}

    scores: list[float] = []
    for cell in cells:
        ay, ax = _find_anchor_center(cell)
        d_cy, d_cx, d_score = _template_match(digit_img, cell)
        p_cy, p_cx, p_score = _template_match(character_img, cell)
        if d_cy < 0 or p_cy < 0:
            scores.append(-1e9)
            continue
        r_d = ((d_cy - ay) ** 2 + (d_cx - ax) ** 2) ** 0.5
        r_p = ((p_cy - ay) ** 2 + (p_cx - ax) ** 2) ** 0.5
        score = (d_score * p_score) - 0.005 * abs(r_d - r_p)
        scores.append(score)

    answer = int(np.argmax(scores)) if scores else 0
    if len(scores) >= 2:
        s_sorted = sorted(scores, reverse=True)
        confidence = max(0.0, min(1.0, (s_sorted[0] - s_sorted[1]) * 5))
    else:
        confidence = 0.5
    return {
        "answer": answer,
        "confidence": confidence,
        "per_cell_scores": [float(s) for s in scores],
    }
