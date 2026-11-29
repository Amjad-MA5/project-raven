"""Copy-paste augmentation: paint of labelled markings pasted onto empty road tiles (training split only).

For every labelled box in a training tile, the marking paint is separated from the asphalt by brightness
(paint is much brighter than the surrounding road). The paint is then pasted onto empty training tiles at
random positions, rotations, flips and small scale changes, only where the target road is valid (not blanked).
New YOLO labels are the bounds of the pasted paint.
"""
from __future__ import annotations

import json
import math
import random
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation, binary_opening, label, rotate


def _paint_cutouts(data: Path, min_contrast: float = 35.0):
    """(rgb crop, paint mask, class) for each labelled box in images/train."""
    coco = json.loads((data / "annotations" / "instances_train.json").read_text())
    images = {im["id"]: im for im in coco["images"]}
    cuts = []
    for ann in coco["annotations"]:
        im = images[ann["image_id"]]
        rgb = np.asarray(Image.open(data / im["file_name"]).convert("RGB"))
        x, y, w, h = ann["bbox"]
        x0, y0, x1, y1 = int(x), int(y), int(math.ceil(x + w)), int(math.ceil(y + h))
        crop = rgb[y0:y1, x0:x1]
        if crop.size == 0 or crop.shape[0] < 8 or crop.shape[1] < 8:
            continue
        lum = crop.mean(axis=2)
        road = lum[lum > 0]
        if road.size < 50:
            continue
        base = np.median(road)
        paint = binary_opening(lum > base + min_contrast, iterations=1)
        lab, n = label(paint)
        if n == 0:
            continue
        sizes = np.bincount(lab.ravel())[1:]
        paint = np.isin(lab, 1 + np.nonzero(sizes >= max(20, 0.05 * sizes.max()))[0])
        if paint.sum() < 40:
            continue
        cuts.append((crop.copy(), binary_dilation(paint), ann["category_id"] - 1, float(base)))
    return cuts


def _transform(crop, mask, rng):
    angle = rng.uniform(0, 360)
    if rng.random() < 0.5:
        crop, mask = crop[:, ::-1], mask[:, ::-1]
    s = rng.uniform(0.9, 1.1)
    if abs(s - 1) > 1e-3:
        h, w = mask.shape
        size = (max(4, int(w * s)), max(4, int(h * s)))
        crop = np.asarray(Image.fromarray(crop).resize(size, Image.BILINEAR))
        mask = np.asarray(Image.fromarray(mask.astype("uint8") * 255).resize(size, Image.NEAREST)) > 0
    crop = np.stack([rotate(crop[..., c], angle, reshape=True, order=1) for c in range(3)], -1)
    mask = rotate(mask.astype("uint8"), angle, reshape=True, order=0) > 0
    ys, xs = np.nonzero(mask)
    return crop[ys.min():ys.max() + 1, xs.min():xs.max() + 1], mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def copy_paste(data, n_images: int = 400, per_image=(1, 3), seed: int = 0, tries: int = 40) -> dict:
    """Write ``images/train_syn`` + ``labels/train_syn`` next to the dataset; returns counts."""
    data = Path(data)
    rng = random.Random(seed)
    cuts = _paint_cutouts(data)
    if not cuts:
        raise ValueError("no paint could be separated from the labelled training boxes")
    empty = [p for p in sorted((data / "images" / "train").glob("*.png"))
             if not (data / "labels" / "train" / (p.stem + ".txt")).read_text().strip()]
    out_img, out_lab = data / "images" / "train_syn", data / "labels" / "train_syn"
    out_img.mkdir(parents=True, exist_ok=True)
    out_lab.mkdir(parents=True, exist_ok=True)
    made = pasted = 0
    for i in range(n_images):
        src = rng.choice(empty)
        rgb = np.asarray(Image.open(src).convert("RGB")).copy()
        valid = rgb.any(axis=2)
        occupied = np.zeros(valid.shape, dtype=bool)
        rows = []
        for _ in range(rng.randint(*per_image)):
            crop, mask, cls, base = cuts[rng.randrange(len(cuts))]
            crop, mask = _transform(crop, mask, rng)
            h, w = mask.shape
            H, W = valid.shape
            if h >= H or w >= W:
                continue
            for _ in range(tries):
                y, x = rng.randrange(0, H - h), rng.randrange(0, W - w)
                region = valid[y:y + h, x:x + w]
                if region.mean() > 0.98 and not occupied[y:y + h, x:x + w].any():
                    target = rgb[y:y + h, x:x + w]
                    # Match the paint's contrast to the target road: shift by the difference of road levels.
                    shift = float(np.median(target[region].mean(axis=1))) - base
                    paint = np.clip(crop.astype(float) + shift * 0.5, 0, 255).astype("uint8")
                    target[mask] = paint[mask]
                    occupied[y:y + h, x:x + w] = True
                    rows.append(f"{cls} {(x + w / 2) / W:.6f} {(y + h / 2) / H:.6f} {w / W:.6f} {h / H:.6f}")
                    pasted += 1
                    break
        if rows:
            name = f"syn{i:05d}_{src.stem}"
            Image.fromarray(rgb).save(out_img / f"{name}.png")
            (out_lab / f"{name}.txt").write_text("\n".join(rows) + "\n")
            made += 1
    return {"cutouts": len(cuts), "images": made, "pasted": pasted, "empty_sources": len(empty)}
