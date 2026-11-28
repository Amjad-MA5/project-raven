"""Tiny PointNet-style segmentation on random crops of a big .laz: a wiring check for laz_loader.torch_data (loading, collation, GPU, forward and
backward), not a model worth keeping. Run it in the torch environment:

    pixi run -e torch python laz-loader/examples/torch_pointnet.py --laz /path/to/big.laz [--out results.json]

Part 1 measures the data path (crops/s and points/s with 0 and N DataLoader workers). Part 2 trains for a few hundred steps to predict ground / not
ground, using PDAL's SMRF ground labels (the file's own classification is not needed): the loss must fall and the accuracy must beat the majority class.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from laz_loader import LazSource
from laz_loader.torch_data import LazRandomCropDataset, collate_batches, padded_collate, to_device


class PointNetSeg(torch.nn.Module):
    """Shared per-point MLP, a global max-pooled descriptor concatenated back to every point, per-point class scores."""

    def __init__(self, in_dim: int, classes: int):
        super().__init__()
        self.local = torch.nn.Sequential(torch.nn.Linear(in_dim, 64), torch.nn.ReLU(), torch.nn.Linear(64, 128), torch.nn.ReLU())
        self.glob = torch.nn.Sequential(torch.nn.Linear(128, 256), torch.nn.ReLU())
        self.head = torch.nn.Sequential(torch.nn.Linear(128 + 256, 128), torch.nn.ReLU(), torch.nn.Linear(128, classes))

    def forward(self, x, mask):
        h = self.local(x)
        g = self.glob(h).masked_fill(~mask[..., None], -1e4).max(dim=1).values
        return self.head(torch.cat([h, g[:, None, :].expand(-1, h.shape[1], -1)], dim=-1))


def inputs(batch, half_extent: float):
    scale = torch.tensor([half_extent, half_extent, 10.0], device=batch["coord"].device)
    return torch.cat([batch["coord"] / scale, batch["feat"]], dim=-1)


def throughput(src, a, workers: int, dev) -> dict:
    ds = LazRandomCropDataset(src, a.batches * a.batch, size=a.size, seed=1, max_points=a.points, features=("rgb",))
    dl = DataLoader(ds, batch_size=a.batch, num_workers=workers, collate_fn=padded_collate(a.points), pin_memory=dev.type == "cuda",
                    prefetch_factor=2 if workers else None)
    t0, first, points, n = time.time(), None, 0, 0
    for b in dl:
        b = to_device(b, dev)
        points += int(b["mask"].sum())
        n += 1
        if first is None:
            first, t1 = time.time() - t0, time.time()
    if dev.type == "cuda":
        torch.cuda.synchronize()
    rest = time.time() - t1
    return {"workers": workers, "crop_m": a.size, "points_per_crop": a.points, "batch": a.batch, "batches": n, "first_batch_s": round(first, 2),
            "batches_per_s_after_first": round((n - 1) / rest, 2), "crops_per_s_after_first": round((n - 1) * a.batch / rest, 1),
            "points_per_s_after_first": int(points * (n - 1) / n / rest)}


def train(src, a, dev) -> dict:
    kw = dict(size=a.train_size, seed=5, max_points=a.train_points, features=("rgb",), origin="xy", labels="classification", label_map={1: 0, 2: 1},
              pdal=["voxel:0.15", "ground:1.0"])
    t0 = time.time()
    collate = padded_collate(a.train_points)
    load = lambda ds: [b for b in DataLoader(ds, batch_size=8, num_workers=a.workers, collate_fn=collate)]
    train_b = load(LazRandomCropDataset(src, a.crops, **kw))
    val = load(LazRandomCropDataset(src, a.val_crops, **{**kw, "seed": 6}))             # other random crops (they may overlap the training ones in space)
    prep = time.time() - t0
    labels = torch.cat([b["label"][b["mask"]] for b in train_b])
    majority = float(max((labels == 0).float().mean(), (labels == 1).float().mean()))
    model = PointNetSeg(3 + 3, 2).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
    half = a.train_size / 2
    losses, rng, t1 = [], np.random.default_rng(0), time.time()
    for step in range(a.steps):
        b = to_device(train_b[int(rng.integers(len(train_b)))], dev)
        logits = model(inputs(b, half), b["mask"])
        loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1), b["label"].flatten(), ignore_index=-1)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
    if dev.type == "cuda":
        torch.cuda.synchronize()
    step_s = (time.time() - t1) / a.steps
    model.eval()
    with torch.no_grad():
        hit = tot = 0
        for b in val:
            b = to_device(b, dev)
            pred = model(inputs(b, half), b["mask"]).argmax(-1)
            ok = b["mask"] & (b["label"] >= 0)
            hit += int((pred[ok] == b["label"][ok]).sum())
            tot += int(ok.sum())
    k = max(1, a.steps // 10)
    return {"crops": a.crops, "val_crops": a.val_crops, "crop_m": a.train_size, "points_per_crop": a.train_points, "labelled_points_train": int(labels.numel()),
            "ground_fraction_train": round(float((labels == 1).float().mean()), 3), "majority_baseline_acc": round(majority, 3),
            "prep_s": round(prep, 1), "steps": a.steps, "loss_first": round(float(np.mean(losses[:k])), 4), "loss_last": round(float(np.mean(losses[-k:])), 4),
            "step_ms": round(step_s * 1000, 1), "val_accuracy": round(hit / max(1, tot), 3), "val_points": tot}


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--laz", required=True)
    p.add_argument("--out")
    p.add_argument("--size", type=float, default=60.0, help="crop edge in metres for the throughput test")
    p.add_argument("--points", type=int, default=16384, help="points per crop kept (random subsample)")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--batches", type=int, default=10)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--crops", type=int, default=48, help="training crops")
    p.add_argument("--val-crops", type=int, default=16, help="validation crops (different random seed)")
    p.add_argument("--train-size", type=float, default=40.0)
    p.add_argument("--train-points", type=int, default=8192)
    p.add_argument("--steps", type=int, default=300)
    a = p.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", dev, torch.cuda.get_device_name(0) if dev.type == "cuda" else "", flush=True)
    src = LazSource(a.laz)
    if src.index is None:                                    # the sidecar is built once (about 50 s for 108 M points) and reused afterwards
        src.build_index()
    out = {"device": str(dev), "gpu": torch.cuda.get_device_name(0) if dev.type == "cuda" else None, "torch": torch.__version__, "points_in_file": len(src)}
    out["throughput"] = []
    for w in (0, a.workers):
        r = throughput(src, a, w, dev)
        print("throughput", r, flush=True)
        out["throughput"].append(r)
    out["training"] = train(src, a, dev)
    print("training", out["training"], flush=True)
    if a.out:
        with open(a.out, "w") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
