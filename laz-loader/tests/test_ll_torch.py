"""PyTorch layer: tensors, collation, datasets, write-back of predictions. Runs in the torch environment (`pixi run test-torch`); skipped elsewhere."""
from __future__ import annotations

import subprocess
import sys

import laspy
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from conftest import ROOT  # noqa: E402,F401
from laz_loader import Batch, LazSource  # noqa: E402
from laz_loader.torch_data import (LazRandomCropDataset, LazTileDataset, apply_predictions, batch_to_torch, collate_batches, collate_padded,  # noqa: E402
                                   iter_torch, padded_collate, tensor_to_world, to_device, uncollate)


def crop(sources, key="pf7", index=0, size=100.0, seed=1, **kw):
    return sources[key].random_batch(index, size=size, seed=seed, **kw)


def test_the_core_package_never_imports_torch():
    code = "import sys, laz_loader; from laz_loader import Batch, LazSource, ChunkIndex; assert 'torch' not in sys.modules, 'torch was imported'"
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def test_sample_layout_dtypes_and_round_trip(sources):
    b = crop(sources)
    d = batch_to_torch(b, features=("rgb", "intensity"), voxel_size=0.5, labels="classification")
    n = len(b)
    assert {"coord", "feat", "grid_coord", "label", "offset", "origin", "scale", "feat_names", "info"} <= set(d)
    assert d["coord"].shape == (n, 3) and d["coord"].dtype == torch.float32
    assert d["feat"].shape == (n, 4) and d["feat"].dtype == torch.float32 and d["feat_names"] == ["red", "green", "blue", "intensity"]
    assert d["grid_coord"].dtype == torch.int32 and d["label"].dtype == torch.int64
    assert d["offset"].tolist() == [n] and d["origin"].dtype == torch.float64 and d["scale"].dtype == torch.float64
    assert np.allclose(d["scale"].numpy(), b.scales)
    for j, c in enumerate(("red", "green", "blue", "intensity")):
        assert np.allclose(d["feat"][:, j].numpy(), b.field(c) / 65535.0, atol=1e-7) and 0.0 <= float(d["feat"][:, j].min()) and float(d["feat"][:, j].max()) <= 1.0
    world = tensor_to_world(d["coord"], d["origin"])
    err = np.abs(world.numpy() - b.xyz()).max()
    naive = np.abs(b.xyz().astype(np.float32).astype(np.float64) - b.xyz()).max()
    assert world.dtype == torch.float64 and err < 1e-3, err
    assert naive > 0.01 and err < naive / 100, f"absolute float32 loses {naive:.3f} m, local coordinates {err:.1e} m"


def test_origin_modes_and_explicit_origin(sources):
    b = crop(sources)
    lo, hi = b.xyz().min(axis=0), b.xyz().max(axis=0)
    c = batch_to_torch(b, features=())["coord"].numpy()
    assert np.all(np.abs(c) <= (hi - lo) / 2 + 1e-3) and c.min(axis=0).max() <= 0 <= c.max(axis=0).min(), "centred on the extent"
    xy = batch_to_torch(b, features=(), origin="xy")["coord"].numpy()
    assert xy[:, 2].min() == 0.0 and abs(xy[:, 0].min() + xy[:, 0].max()) < 1e-2, "z measured from the lowest point"
    mn = batch_to_torch(b, features=(), origin="min")["coord"].numpy()
    assert (mn.min(axis=0) == 0).all()
    p0 = b.xyz()[0]
    d = batch_to_torch(b, features=(), origin=p0)
    assert np.allclose(d["origin"].numpy(), p0, atol=1e-9) and np.abs(d["coord"][0].numpy()).max() == 0.0
    assert np.abs(tensor_to_world(d["coord"], d["origin"]).numpy() - b.xyz()).max() < 1e-3
    for bad in ("centre", (1.0, 2.0), "xyz"):
        with pytest.raises(ValueError):
            batch_to_torch(b, origin=bad)


def test_features(sources):
    b = crop(sources)
    d = batch_to_torch(b, features=("xyz",))
    assert torch.equal(d["feat"], d["coord"]) and d["feat_names"] == ["x", "y", "z"]
    z = batch_to_torch(b, features=("z", "ones"))
    assert torch.equal(z["feat"][:, 0], z["coord"][:, 2]) and (z["feat"][:, 1] == 1).all()
    g = batch_to_torch(b, features=("gps_time",))["feat"]
    assert float(g.min()) == 0.0 and g.shape == (len(b), 1)
    r = batch_to_torch(b, features=("return_number", "number_of_returns"))["feat"].numpy()
    assert np.array_equal(r[:, 0], b.field("return_number")) and np.array_equal(r[:, 1], b.field("number_of_returns"))
    nb = b.pdal("normals:8")
    f = batch_to_torch(nb, features=("NormalX", "NormalY", "NormalZ", "rgb"))
    assert np.allclose(f["feat"][:, 2].numpy(), nb.field("NormalZ")) and f["feat"].shape[1] == 6, "dimensions added by PDAL are features by name"
    assert batch_to_torch(b, features=())["feat"].shape == (len(b), 0)
    with pytest.raises(ValueError, match="no colour"):
        batch_to_torch(crop(sources, "pf0"))
    with pytest.raises(ValueError, match="unknown feature"):
        batch_to_torch(b, features=("temperature",))


def test_grid_coord_marks_voxels(sources):
    b = crop(sources)
    v = 0.5
    d = batch_to_torch(b, features=(), voxel_size=v)
    g, xyz = d["grid_coord"].numpy().astype(np.int64), b.xyz()
    ext = xyz.max(axis=0) - xyz.min(axis=0)
    assert (g >= 0).all() and (g.max(axis=0) <= ext / v + 1e-6).all() and (g.max(axis=0) >= ext / v - 1.0 - 1e-6).all()
    cells = {}
    for key, p in zip(map(tuple, g), xyz):
        cells.setdefault(key, []).append(p)
    spread = max(float((np.ptp(np.array(ps), axis=0)).max()) for ps in cells.values())
    assert spread < v + 1e-6, "points sharing a voxel are less than one voxel apart"
    assert len(cells) > 100
    with pytest.raises(ValueError):
        batch_to_torch(b, voxel_size=-1.0)


def test_labels_and_label_map(sources):
    b = crop(sources)
    raw = b.field("classification")
    assert len(np.unique(raw)) > 2, "the synthetic data has several classes"
    d = batch_to_torch(b, features=(), labels="classification")
    assert d["label"].dtype == torch.int64 and np.array_equal(d["label"].numpy(), raw)
    m = batch_to_torch(b, features=(), labels="classification", label_map={2: 0, 5: 1}, ignore_index=255)["label"].numpy()
    want = np.full(len(raw), 255)
    want[raw == 2], want[raw == 5] = 0, 1
    assert np.array_equal(m, want) and (m == 255).any()


def test_empty_batch_gives_empty_tensors(sources):
    e = Batch.empty(sources["pf7"].header)
    d = batch_to_torch(e, features=("rgb",), voxel_size=1.0, labels="classification")
    assert d["coord"].shape == (0, 3) and d["feat"].shape == (0, 3) and d["grid_coord"].shape == (0, 3) and d["label"].shape == (0,) and d["offset"].tolist() == [0]
    c = collate_batches([d, batch_to_torch(crop(sources), features=("rgb",), voxel_size=1.0, labels="classification")])
    assert c["offset"][0] == 0 and len(c["coord"]) == c["offset"][-1]


def test_collate_and_uncollate(sources):
    bs = [crop(sources, index=i, size=60.0, max_points=1500 + 500 * i) for i in range(3)]
    ds = [batch_to_torch(b, features=("rgb",), voxel_size=0.5, labels="classification") for b in bs]
    c = collate_batches(ds)
    assert c["offset"].tolist() == np.cumsum([len(b) for b in bs]).tolist() and c["coord"].shape == (sum(map(len, bs)), 3)
    assert c["origin"].shape == (3, 3) and c["scale"].shape == (3, 3) and len(c["info"]) == 3 and c["feat_names"] == ["red", "green", "blue"]
    back = uncollate(c)
    for a, s in zip(back, ds):
        assert all(torch.equal(a[k], s[k]) for k in ("coord", "feat", "grid_coord", "label", "offset", "origin", "scale"))
    world = tensor_to_world(c["coord"], c["origin"], c["offset"]).numpy()
    assert np.abs(world - np.concatenate([b.xyz() for b in bs])).max() < 1e-3
    with pytest.raises(ValueError, match="one origin per sample"):
        tensor_to_world(c["coord"], c["origin"])
    assert collate_batches([None, ds[0], None])["offset"].tolist() == [len(bs[0])] and collate_batches([None, None]) is None
    with pytest.raises(ValueError, match="differ"):
        collate_batches([ds[0], batch_to_torch(bs[1], features=("intensity",))])


def test_padded_collate_cuts_and_pads(sources):
    big = crop(sources, size=100.0)
    small = big.take(slice(0, 300))
    assert len(big) > 1000
    ds = [batch_to_torch(x, features=("rgb",), labels="classification") for x in (big, small)]
    out = collate_padded(ds, num_points=1000, ignore_index=-7)
    assert out["coord"].shape == (2, 1000, 3) and out["feat"].shape == (2, 1000, 3) and out["mask"].sum(dim=1).tolist() == [1000, 300]
    assert (out["label"][1, 300:] == -7).all() and (out["coord"][1, 300:] == 0).all() and (out["label"][0] >= 0).all()
    rows = lambda t: {tuple(r) for r in t.numpy().tolist()}
    assert rows(out["coord"][0]) <= rows(ds[0]["coord"]) and len(rows(out["coord"][0])) == 1000, "distinct points of the sample"
    assert torch.equal(out["coord"][1, :300], ds[1]["coord"]), "a short sample keeps its order"
    assert padded_collate(1000)(ds)["coord"].shape == (2, 1000, 3)


def test_tile_dataset_covers_the_file_once(sources):
    src = sources["tiles"]
    ds = LazTileDataset(src, 60.0, features=("rgb",))
    assert len(ds) > 10
    items = [ds[i] for i in range(len(ds))]
    assert sum(len(s["coord"]) for s in items) == len(src), "tiles partition the file"
    grid = {n: (lo, hi) for n, (r, c, lo, hi) in enumerate(src.tile_grid(60.0))}
    for s in items[:5]:
        lo, hi = grid[s["info"]["tile_number"]]
        w = tensor_to_world(s["coord"], s["origin"]).numpy()
        lo_m, hi_m = np.array(lo) * src.scale[:2] + src.offset[:2], np.array(hi) * src.scale[:2] + src.offset[:2]
        assert (w[:, :2] >= lo_m - 1e-3).all() and (w[:, :2] <= hi_m + 1e-3).all()
    sparse = LazTileDataset(src, 60.0, min_points=3000, features=("rgb",))
    got = [sparse[i] for i in range(len(sparse))]
    assert len(sparse) <= len(ds) and all(g is None or len(g["coord"]) >= 3000 for g in got) and collate_batches(got) is not None


def test_random_crop_dataset_is_a_pure_function_of_seed_and_index(sources):
    src = sources["pf7"]
    ds = LazRandomCropDataset(src, 5, size=80.0, seed=4, max_points=2000, features=("rgb",))
    assert len(ds) == 5
    for i in range(5):
        want = batch_to_torch(src.random_batch(i, size=80.0, seed=4, max_points=2000), features=("rgb",))
        assert torch.equal(ds[i]["coord"], want["coord"]) and torch.equal(ds[i]["origin"], want["origin"])
    ds.set_epoch(1)
    want = batch_to_torch(src.random_batch(5, size=80.0, seed=4, max_points=2000), features=("rgb",))
    assert torch.equal(ds[0]["coord"], want["coord"]), "epoch 1 continues with crop 5"
    with pytest.raises(IndexError):
        ds[5]


def _loader(ds, workers, ctx=None):
    return torch.utils.data.DataLoader(ds, batch_size=2, num_workers=workers, collate_fn=collate_batches, multiprocessing_context=ctx, shuffle=False)


def _collect(loader):
    out = {}
    for batch in loader:
        for s in uncollate(batch):
            out[s["info"]["index"]] = float(s["coord"].double().sum())
    return out


def test_workers_see_every_crop_exactly_once_and_the_same_crops(sources):
    ds = LazRandomCropDataset(sources["pf7"], 8, size=80.0, seed=9, max_points=1500, features=("rgb",))
    solo = _collect(_loader(ds, 0))
    assert sorted(solo) == list(range(8))
    two = _collect(_loader(ds, 2))
    assert sorted(two) == list(range(8)) and two == solo, "workers split the crops without repeating or changing any"


def test_pdal_filters_run_inside_forked_workers(sources):
    ds = LazRandomCropDataset(sources["pf7"], 4, size=80.0, seed=9, max_points=1500, pdal="outlier", features=("rgb",))
    assert _collect(_loader(ds, 2)) == _collect(_loader(ds, 0)), "PDAL in a worker gives the same points as in the main process"


@pytest.mark.slow
def test_datasets_work_in_spawned_workers(sources):
    ds = LazRandomCropDataset(sources["pf7"], 4, size=80.0, seed=9, max_points=1500, features=("rgb",))
    assert _collect(_loader(ds, 2, "spawn")) == _collect(_loader(ds, 0)), "the source, index and options survive pickling"


def test_pdal_ground_labels_in_a_dataset(sources):
    ds = LazRandomCropDataset(sources["pf7"], 2, size=100.0, seed=2, max_points=3000, pdal="ground", features=("rgb",),
                              labels="classification", label_map={1: 0, 2: 1})
    s = ds[0]
    assert set(s["label"].unique().tolist()) <= {-1, 0, 1} and (s["label"] >= 0).any() and s["info"]["pdal"] == ["filters.smrf"]


def test_iter_torch_runs_a_model_over_tiles(sources):
    src = sources["tiles"]
    got = list(iter_torch(src.tiles(120.0), features=("rgb",)))
    assert sum(len(s["coord"]) for s in got) == len(src) and all(s["coord"].dtype == torch.float32 for s in got)


def test_apply_predictions_replaces_only_the_dimension(sources, tmp_path):
    b = crop(sources, size=60.0)
    n = len(b)
    pred = torch.randint(0, 3, (n,))
    r = apply_predictions(b, pred, inverse_map={0: 2, 1: 5, 2: 6})
    lut = np.array([2, 5, 6])
    assert np.array_equal(r.field("classification"), lut[pred.numpy()])
    names = [d for d in b.dimensions if d != "classification"]
    assert all(np.array_equal(r.field(d), b.field(d)) for d in names) and np.array_equal(r.ints, b.ints)
    assert np.array_equal(b.field("classification"), crop(sources, size=60.0).field("classification")), "the input batch is not modified"
    path = r.save(tmp_path / "pred.laz")
    assert np.array_equal(laspy.read(str(path)).classification, r.field("classification")), "survives writing and reading a .laz"
    with pytest.raises(KeyError, match="inverse_map"):
        apply_predictions(b, torch.full((n,), 9), inverse_map={0: 2})
    with pytest.raises(ValueError, match="one value per point"):
        b.with_dimension("classification", np.zeros(n - 1))
    with pytest.raises(ValueError, match="integers"):
        b.with_dimension("classification", np.full(n, 1.5))
    with pytest.raises(KeyError):
        b.with_dimension("temperature", np.zeros(n))
    old = crop(sources, "pf0", size=60.0)
    with pytest.raises(ValueError, match="do not fit"):
        old.with_dimension("classification", np.full(len(old), 40))                       # point formats 0-5 keep classification in 5 bits
    with pytest.raises(ValueError, match="do not fit"):
        b.with_dimension("classification", np.full(n, -1))


def test_batch_to_torch_method_matches_function(sources):
    b = crop(sources)
    assert torch.equal(b.to_torch(features=("rgb",))["coord"], batch_to_torch(b, features=("rgb",))["coord"])


def test_dtype_option(sources):
    d = batch_to_torch(crop(sources), features=("rgb",), dtype=torch.float64)
    assert d["coord"].dtype == torch.float64 and d["feat"].dtype == torch.float64


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_gpu_transfer_and_backward(sources):
    d = batch_to_torch(crop(sources, max_points=4000), features=("rgb",), voxel_size=0.5, device="cuda")
    assert d["coord"].is_cuda and d["grid_coord"].is_cuda and d["feat_names"] == ["red", "green", "blue"] and isinstance(d["info"], dict)
    w = torch.nn.Linear(6, 4).cuda()
    out = w(torch.cat([d["coord"], d["feat"]], 1))
    out.square().mean().backward()
    assert torch.isfinite(w.weight.grad).all()
    back = to_device(d, "cpu")
    assert not back["coord"].is_cuda and np.abs(tensor_to_world(back["coord"], back["origin"]).numpy()).max() > 1e5
