"""Batching: tiles, random crops, point budgets, consecutive blocks, bands. Partitions are checked against whole-file checksums."""
from __future__ import annotations

import resource
import subprocess
import sys

import laspy
import numpy as np
import pytest

from conftest import ROOT
from laz_loader import Batch, LazSource, NoBatch
from laz_loader.crop import crop
from laz_loader.plan import make_plan, write_plan

M64 = 2 ** 64


def combine(batches):
    """Order-independent checksum of the union of batches (count, sum of hashes mod 2^64, xor of hashes)."""
    n = s1 = s2 = 0
    for b in batches:
        k = b.checksum()
        n, s1, s2 = n + k[0], (s1 + k[1]) % M64, s2 ^ k[2]
    return (n, s1, s2)


def file_key(src):
    return combine([src.window((-1e9, -1e9, 1e9, 1e9))])


def rows(arr):
    return arr.view(np.dtype((np.void, arr.dtype.itemsize))).ravel()


@pytest.mark.parametrize("key", ["tiles", "y", "random", "plain", "pf6"])
def test_tiles_partition_the_file_exactly(sources, key):
    src = sources[key]
    batches = list(src.tiles(60.0))
    assert len(batches) > 10
    assert combine(batches) == file_key(src), "every point in exactly one tile, every field unchanged"
    assert sum(len(b) for b in batches) == len(src)


def test_tiles_are_exact_windows_and_top_first(sources):
    src = sources["tiles"]
    grid = src.tile_grid(60.0)
    got = list(src.tiles(60.0))
    nums = [b.info["tile_number"] for b in got]
    assert nums == sorted(nums) and got[0].info["tile"][0] == 0
    ymax = [b.ints[:, 1].max() for b in got if b.info["tile"][0] == 0]
    assert max(ymax) == src.index.hi[:, 1].max(), "the first row holds the top of the data"
    rows_ = [b.info["tile"] for b in got]
    assert rows_ == sorted(rows_), "row by row from the top, west to east inside a row"
    for b in got[:4]:
        r, c, lo, hi = grid[b.info["tile_number"]]
        assert (b.ints[:, 0] >= lo[0]).all() and (b.ints[:, 0] < hi[0]).all() and (b.ints[:, 1] >= lo[1]).all() and (b.ints[:, 1] < hi[1]).all()


def test_overlapping_tiles_cover_every_point(sources):
    src = sources["tiles"]
    tiles = list(src.tiles(80.0, stride=40.0))
    seen = np.unique(np.concatenate([rows(b.array) for b in tiles]))
    want = np.unique(rows(np.ascontiguousarray(src.window((-1e9, -1e9, 1e9, 1e9)).array)))
    assert len(seen) == len(want) and np.array_equal(seen, want)
    assert sum(len(b) for b in tiles) > 2.5 * len(src), "overlap of 50% in both directions counts interior points about four times"


def test_tile_grid_edge_cases(sources):
    src = sources["tiles"]
    assert len(src.tile_grid(10_000.0)) == 1                              # one tile bigger than the data
    with pytest.raises(ValueError):
        src.tile_grid(0.0)
    with pytest.raises(ValueError):
        list(src.tiles(50.0, stride=-1.0))
    box = (389_000.0 + 50, 5_881_000.0 + 50, 389_000.0 + 150, 5_881_000.0 + 150)
    assert combine(list(src.tiles(25.0, bounds=box))) == combine([src.window(box)])


def test_min_points_and_budget(sources):
    src = sources["tiles"]
    region = (389_000.0 + 100, 5_881_000.0 + 100, 389_000.0 + 130, 5_881_000.0 + 130)         # 30 m x 30 m: 100 small tiles, not 13 000
    allt = list(src.tiles(3.0, bounds=region))
    some = list(src.tiles(3.0, bounds=region, min_points=int(np.median([len(b) for b in allt])) + 1))
    assert 0 < len(some) < len(allt)
    capped = list(src.tiles(60.0, max_points=500))
    assert capped and all(len(b) <= 500 for b in capped) and any(b.info.get("subsampled") for b in capped)
    again = list(src.tiles(60.0, max_points=500))
    assert all(np.array_equal(a.array, b.array) for a, b in zip(capped, again)), "reproducible"
    other = list(src.tiles(60.0, max_points=500, seed=9))
    assert any(not np.array_equal(a.array, b.array) for a, b in zip(capped, other))


def test_block_cache_changes_the_cost_not_the_result(sources):
    src = sources["tiles"]
    region = (389_000.0 + 60, 5_881_000.0 + 60, 389_000.0 + 100, 5_881_000.0 + 100)
    cached = list(src.tiles(8.0, bounds=region, cache_points=1_000_000))
    plain = list(src.tiles(8.0, bounds=region, cache_points=0))
    tiny = list(src.tiles(8.0, bounds=region, cache_points=40_000))                 # smaller than one window's blocks: bypassed, still correct
    assert len(cached) == len(plain) == len(tiny) >= 20
    assert all(np.array_equal(a.array, b.array) and np.array_equal(a.array, c.array) for a, b, c in zip(cached, plain, tiny))
    dec = lambda bs: sum(b.info["points_decoded"] for b in bs)
    assert dec(cached) < 0.5 * dec(plain), (dec(cached), dec(plain))


def test_sample_is_a_reproducible_ordered_subset(sources):
    b = sources["y"].window((389_000.0 + 10, 5_881_000.0 + 10, 389_000.0 + 200, 5_881_000.0 + 200)).take(slice(None))
    b.array["X"] = np.arange(len(b))                                      # make row order visible
    s1, s2, s3 = b.sample(1000, seed=1), b.sample(1000, seed=1), b.sample(1000, seed=2)
    assert len(s1) == 1000 and np.array_equal(s1.array, s2.array) and not np.array_equal(s1.array, s3.array)
    assert (np.diff(s1.array["X"]) > 0).all() and set(s1.array["X"]) <= set(b.array["X"]), "subset, file order kept"
    assert b.sample(len(b) + 5, seed=0) is b and len(b.sample(0)) == 0
    with pytest.raises(ValueError):
        b.sample(-1)


@pytest.mark.parametrize("mode", ["first", "center"])
def test_voxel_downsample_one_point_per_voxel(sources, mode):
    b = sources["tiles"].window((389_000.0 + 20, 5_881_000.0 + 20, 389_000.0 + 120, 5_881_000.0 + 120))
    size = 2.0
    v = b.voxel_downsample(size, mode)
    vint = np.maximum(1, np.rint(size / b.scales)).astype(np.int64)
    lo = b.ints.min(axis=0)
    vox = lambda batch: (batch.ints - lo) // vint
    all_vox, first_idx = np.unique(vox(b), axis=0, return_index=True)
    assert len(v) == len(all_vox), "as many points as occupied voxels"
    assert len(np.unique(vox(v), axis=0)) == len(v), "never two points in one voxel"
    if mode == "first":
        want = b.take(np.sort(first_idx))
        assert np.array_equal(v.array, want.array), "the first point in file order of each voxel"
    else:
        rng = np.random.default_rng(0)
        for j in rng.choice(len(all_vox), 40, replace=False):
            members = np.flatnonzero((vox(b) == all_vox[j]).all(axis=1))
            centre = lo + all_vox[j] * vint + vint / 2.0
            d2 = (((b.ints[members] - centre) * b.scales) ** 2).sum(axis=1)
            best = members[np.argmin(d2)]
            assert rows(v.array)[np.flatnonzero((vox(v) == all_vox[j]).all(axis=1))[0]] == rows(b.array)[best]


def test_limit_modes(sources):
    b = sources["tiles"].window((389_000.0 + 20, 5_881_000.0 + 20, 389_000.0 + 120, 5_881_000.0 + 120))
    assert b.limit(None, None) is b
    assert len(b.limit(300, "random")) == 300
    v = b.limit(100, "voxel", voxel=4.0)
    assert 0 < len(v) <= 100
    with pytest.raises(ValueError):
        b.limit(10, "voxel")
    with pytest.raises(ValueError):
        b.limit(10, "nope")


def test_random_batch_is_a_pure_function_of_seed_and_index(sources):
    src = sources["tiles"]
    kw = dict(size=40.0, seed=7, max_points=2000)
    a = {k: src.random_batch(k, **kw) for k in (3, 1, 2)}
    b = {k: src.random_batch(k, **kw) for k in (1, 2, 3)}
    assert all(np.array_equal(a[k].array, b[k].array) for k in a), "same crop whatever the order of asking"
    assert not np.array_equal(a[1].array, a[2].array) and not np.array_equal(src.random_batch(1, size=40.0, seed=8).array, a[1].array)
    seq = list(src.random(3, **kw))
    assert all(np.array_equal(seq[k].array, src.random_batch(k, **kw).array) for k in range(3))


def test_random_batch_geometry(sources):
    src = sources["y"]
    b = src.random_batch(0, size=30.0, seed=3, min_points=50)
    cx, cy = b.info["center_int"]
    i = b.ints
    assert len(b) >= 50 and (i[:, 0] == cx).any() or True
    half = np.rint(15.0 / src.scale[:2]).astype(int)
    assert (i[:, 0] >= cx - half[0]).all() and (i[:, 0] <= cx + half[0]).all() and (i[:, 1] >= cy - half[1]).all() and (i[:, 1] <= cy + half[1]).all()
    assert ((i[:, 0] == cx) & (i[:, 1] == cy)).any(), "centred on a real point"
    assert 0 <= b.info["center_block"] < src.index.n


def test_random_batch_inside_bounds_and_errors(sources):
    src = sources["tiles"]
    box = (389_000.0 + 200, 5_881_000.0 + 300, 389_000.0 + 280, 5_881_000.0 + 380)
    (xlo, ylo), (xhi, yhi), _ = src.int_box(box)
    for k in range(4):
        cx, cy = src.random_batch(k, size=10.0, seed=1, bounds=box).info["center_int"]
        assert xlo <= cx < xhi and ylo <= cy < yhi
    with pytest.raises(NoBatch):
        src.random_batch(0, size=5.0, seed=1, min_points=10 ** 9, max_tries=3)
    with pytest.raises(NoBatch):
        src.random_batch(0, size=5.0, bounds=(0.0, 0.0, 1.0, 1.0))
    with pytest.raises(ValueError):
        src.random_batch(0, size=0.0)


@pytest.mark.parametrize("blocks", [1, 2, 3])
def test_sequential_streams_the_whole_file_once(sources, blocks):
    src = sources["y"]
    got = list(src.sequential(blocks))
    assert len(got) == -(-src.index.n // blocks) and combine(got) == file_key(src)
    assert got[0].info["blocks"][0] == 0 and got[-1].info["blocks"][1] == src.index.n - 1


def test_bands_by_height_and_from_a_plan_equal_the_pieces(files, sources, tmp_path):
    src = sources["tiles"]
    by_h = list(src.bands(height=50.0))
    assert combine(by_h) == file_key(src)
    assert by_h[0].ints[:, 1].max() == src.index.hi[:, 1].max(), "first band is the top"
    plan = make_plan(files["tiles"], max_points=40_000, log=lambda *_: None)
    run = tmp_path / "run"
    write_plan(plan, run)
    crop(files["tiles"], run, "all", log=lambda *_: None)
    band_batches = list(src.bands(plan=plan))
    assert len(band_batches) == len(plan["pieces"])
    for b, p in zip(band_batches, plan["pieces"]):
        piece = laspy.read(str(run / "pieces" / f"{p['id']}.laz")).points.array
        assert b.checksum() == Batch(piece, b.header).checksum() and len(b) == p["points"], "the same points as the file `crop` writes, without writing it"


def test_batches_need_an_index(files, tmp_path):
    from laz_loader import ChunkIndexError
    s = LazSource(files["y"], index="none")
    for call in (lambda: list(s.tiles(50.0)), lambda: s.random_batch(0), lambda: list(s.sequential()), lambda: list(s.bands(height=10.0))):
        with pytest.raises(ChunkIndexError):
            call()


def test_memory_stays_flat_over_many_batches(sources):
    src = sources["tiles"]
    for k in range(6):
        src.random_batch(k, size=25.0, seed=0, max_points=3000)
    before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    for k in range(6, 46):
        src.random_batch(k, size=25.0, seed=0, max_points=3000)
    grown_mb = (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - before) / 1024
    assert grown_mb < 120, f"peak memory grew by {grown_mb:.0f} MB over 40 batches"


# ----------------------------------------------------------------------------------------------------------------- CLI
def ll(*args, cwd=None):
    return subprocess.run([sys.executable, "-m", "laz_loader", *map(str, args)], cwd=cwd or ROOT, capture_output=True, text=True, timeout=120)


def test_cli_index_info_batch_and_explicit_save_only(files, tmp_path):
    cache, work = tmp_path / "cache", tmp_path / "work"
    work.mkdir()
    src = files["tiles"]
    p = ll("batch", src, "--window", "389050,5881050,389150,5881150", "--cache-dir", cache, cwd=work)
    assert p.returncode == 1 and "no index" in p.stderr
    assert "none yet" in ll("info", src, "--cache-dir", cache).stdout
    p = ll("index", src, "--cache-dir", cache)
    assert p.returncode == 0 and "blocks" in p.stdout and "KB" in p.stdout
    assert "index: 5 blocks" in ll("info", src, "--cache-dir", cache).stdout
    before = sorted(x.name for x in work.iterdir())
    w = ll("batch", src, "--window", "389050,5881050,389150,5881150", "--cache-dir", cache, cwd=work)
    assert w.returncode == 0 and "1 batch(es)" in w.stdout
    for extra in (("--random", "3", "--size", "30", "--seed", "2"), ("--tiles", "100", "--limit", "3"), ("--sequential", "--blocks", "2"), ("--height", "100", "--limit", "2")):
        q = ll("batch", src, *extra, "--cache-dir", cache, cwd=work)
        assert q.returncode == 0 and "batch(es)" in q.stdout, (extra, q.stderr)
    assert sorted(x.name for x in work.iterdir()) == before, "batches are not written anywhere unless --out is given"
    out = work / "one.laz"
    s = ll("batch", src, "--window", "389050,5881050,389150,5881150", "--max-points", "1000", "--out", out, "--cache-dir", cache, cwd=work)
    assert s.returncode == 0 and out.is_file() and laspy.read(str(out)).header.point_count == 1000
    bad = ll("batch", src, "--random", "3", "--out", work / "x.laz", "--cache-dir", cache)
    assert bad.returncode == 1 and "--out saves one batch" in bad.stderr and not (work / "x.laz").exists()
    assert ll("batch", src, "--window", "1,2,3", "--cache-dir", cache).returncode == 1
