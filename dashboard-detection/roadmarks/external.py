"""Public datasets converted to this package's YOLO layout.

RoadTrafficMARKS (Zenodo 10.5281/zenodo.8166118, CC-BY-4.0, SROADEX project): 10,057 aerial
orthoimage tiles of 256 x 256 px (Spanish PNOA, roughly 10-12 cm/px: a ~5 m arrow is ~40-48 px)
with YOLO boxes for 12 road-marking classes. Attribution required when redistributing derived work.
"""
from __future__ import annotations

import io
import random
import zipfile
from pathlib import Path

from PIL import Image

RTM_CLASSES = ["Curved arrow", "Straight arrow", "Pedestrian crossing", "Straight-right merge arrow", "Merge arrow",
               "Left arrow", "Yield", "Stop", "Right arrow", "Straight-left merge arrow", "Speed limit",
               "Straight-right-left merge arrow"]
RTM_ARROWS = {0, 1, 3, 4, 5, 8, 9, 11}


def _rtm_tiles(zip_path: Path, mapping: dict):
    z = zipfile.ZipFile(zip_path)
    names = set(z.namelist())
    for img in sorted(n for n in names if n.endswith(".png") and "/images/" in n):
        lab = img.replace("/images/", "/labels/")[:-4] + ".txt"
        rows = []
        if lab in names:
            for line in z.read(lab).decode().splitlines():
                p = line.split()
                if len(p) == 5 and int(p[0]) in mapping:
                    rows.append((mapping[int(p[0])], *map(float, p[1:])))
        yield z, img, rows


def roadtrafficmarks(src, out, mapping: dict | None = None, names=("Arrows",), canvas: int = 640,
                     seed: int = 0) -> dict:
    """Mosaic 2 x 2 RTM tiles into ``canvas`` px images (native pixel size kept, random offset, black pad).

    ``mapping``: RTM class index -> output class index (default: every arrow type -> 0, others dropped).
    """
    src, out = Path(src), Path(out)
    mapping = mapping if mapping is not None else {c: 0 for c in RTM_ARROWS}
    rng = random.Random(seed)
    counts = {}
    for split, zname in (("train", "train.zip"), ("val", "valid.zip"), ("test", "test.zip")):
        tiles = list(_rtm_tiles(src / zname, mapping))
        rng.shuffle(tiles)
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        n_img = n_box = 0
        for k in range(0, len(tiles), 4):
            group = tiles[k:k + 4]
            im = Image.new("RGB", (canvas, canvas))
            ox, oy = rng.randint(0, canvas - 512), rng.randint(0, canvas - 512)
            lines = []
            for j, (z, name, rows) in enumerate(group):
                tile = Image.open(io.BytesIO(z.read(name))).convert("RGB")
                tx, ty = ox + 256 * (j % 2), oy + 256 * (j // 2)
                im.paste(tile, (tx, ty))
                w, h = tile.size
                for c, x, y, bw, bh in rows:
                    lines.append(f"{c} {(tx + x * w) / canvas:.6f} {(ty + y * h) / canvas:.6f} "
                                 f"{bw * w / canvas:.6f} {bh * h / canvas:.6f}")
            stem = f"rtm_{split}_{k // 4:05d}"
            im.save(out / "images" / split / f"{stem}.png")
            (out / "labels" / split / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
            n_img += 1
            n_box += len(lines)
        counts[split] = {"images": n_img, "boxes": n_box}
    (out / "data.yaml").write_text(f"path: {out.resolve()}\ntrain: images/train\nval: images/val\ntest: images/test\n"
                                   "names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(names)))
    (out / "SOURCE.txt").write_text("RoadTrafficMARKS, SROADEX project, Zenodo doi:10.5281/zenodo.8166118, "
                                    "licence CC-BY-4.0. Converted: arrow classes merged, 2x2 mosaics.\n")
    return counts
