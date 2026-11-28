"""Core: chunk index, windows, Batch. Every window is compared with a brute-force read of the whole file (laspy, no index)."""
from __future__ import annotations

import functools
import io
import shutil

import laspy
import numpy as np
import pytest

from synth_formats import FORMATS, X_RANGE, Y_RANGE, Z_RANGE, make_any
from laz_loader import Batch, ChunkIndex, ChunkIndexError, LazSource, WindowTooLarge
from laz_loader import index as index_mod
from laz_loader.source import to_int


def quiet(*_a, **_k):
    pass


@functools.lru_cache(maxsize=None)
def whole(path):
    """The whole file read without any index (cached: tests only read it)."""
    a = laspy.read(str(path)).points.array
    a.flags.writeable = False
    return a


def canon(arr):
    return arr[np.lexsort([arr[n] for n in arr.dtype.names[::-1]])]


def same_points(got: np.ndarray, want: np.ndarray, header) -> bool:
    """Same multiset of records: exact (canonical order) for small sets, order-independent 64-bit checksum + count for large ones."""
    if got.dtype != want.dtype or len(got) != len(want):
        return False
    if len(got) <= 25_000:
        return bool(np.array_equal(canon(got), canon(want)))
    return Batch(got, header).checksum() == Batch(want, header).checksum()


def oracle(path, lo, hi, z=None):
    a = whole(path)
    m = (a["X"] >= lo[0]) & (a["X"] < hi[0]) & (a["Y"] >= lo[1]) & (a["Y"] < hi[1])
    if z is not None:
        m &= (a["Z"] >= z[0]) & (a["Z"] < z[1])
    return a[m]


def random_windows(src, seed, k=10):
    """Metre windows: random sizes and places (some outside the data, some tiny), plus ones with edges on exact point coordinates."""
    rng = np.random.default_rng(seed)
    sc, off = src.scale, src.offset
    out = []
    for _ in range(k):
        cx, cy = rng.integers(*X_RANGE), rng.integers(*Y_RANGE)
        hx, hy = rng.integers(1, 120_000), rng.integers(1, 120_000)
        out.append(((cx - hx) * sc[0] + off[0], (cy - hy) * sc[1] + off[1], (cx + hx) * sc[0] + off[0], (cy + hy) * sc[1] + off[1]))
    a = whole(src.path)
    p = a[rng.integers(0, len(a))]
    x, y = int(p["X"]), int(p["Y"])
    out.append((x * sc[0] + off[0], y * sc[1] + off[1], (x + 1) * sc[0] + off[0], (y + 1) * sc[1] + off[1]))            # exactly the one-step cell of a point
    out.append((x * sc[0] + off[0], y * sc[1] + off[1], x * sc[0] + off[0], (y + 5) * sc[1] + off[1]))                   # zero width: empty
    out.append((-1e9, -1e9, 1e9, 1e9))                                                                                   # everything
    out.append((0.0, 0.0, 1.0, 1.0))                                                                                     # nowhere near the data
    return out


# ---------------------------------------------------------------------------------------------------------------- index
def test_layout_and_blocks(files, sources):
    lay = index_mod.layout(files["y"])
    assert lay == {"compressed": True, "chunk_size": 50_000, "variable": False, "copc": False}
    assert index_mod.layout(files["plain"])["compressed"] is False
    idx = sources["y"].index
    assert idx.n == 5 and idx.count.tolist() == [50_000] * 4 + [30_000] and idx.first.tolist() == [0, 50_000, 100_000, 150_000, 200_000]
    assert idx.points == 230_000 == len(sources["y"])


@pytest.mark.parametrize("key", ["y", "tiles", "random", "plain", "pf0", "pf3", "pf6", "pf8"])
def test_index_boxes_equal_brute_force(files, sources, key):
    a = whole(files[key])
    idx = sources[key].index
    assert idx.points == len(a)
    for i in range(idx.n):
        s = a[idx.first[i]:idx.first[i] + idx.count[i]]
        for j, name in enumerate("XYZ"):
            assert idx.lo[i, j] == s[name].min() and idx.hi[i, j] == s[name].max(), (key, i, name)


def test_index_file_contract(sources):
    p = sources["y"].index_file
    with np.load(p) as z:
        assert set(z.files) == {"first", "count", "lo", "hi", "meta", "occ"}
        assert z["first"].dtype == np.int64 and z["count"].dtype == np.int32 and z["lo"].shape == (5, 3) == z["hi"].shape
        assert z["occ"].dtype == np.uint8 and z["occ"].shape == (5, 32)                    # 16 x 16 cells, packed bits
    meta = sources["y"].index.meta
    for k in ("index_version", "fingerprint", "sha256", "size", "points", "block", "scale", "offset", "las_version", "point_format", "created"):
        assert k in meta
    assert p.stat().st_size < 10_000


def test_save_load_round_trip(sources, tmp_path):
    idx = sources["tiles"].index
    q = idx.save(tmp_path / "x.lli.npz")
    back = ChunkIndex.load(q)
    assert all(np.array_equal(getattr(idx, f), getattr(back, f)) for f in ("first", "count", "lo", "hi")) and back.meta == idx.meta


@pytest.mark.parametrize("key", ["tiles", "y", "random", "pf6"])
def test_select_never_misses_a_block_that_holds_points(files, sources, key):
    src = sources[key]
    a, idx = whole(files[key]), src.index
    assert idx.occ is not None and idx.occ.shape == (idx.n, 16, 16)
    for box in random_windows(src, 5, k=8):
        lo, hi, _ = src.int_box(box)
        ids = set(idx.select(lo, hi).tolist())
        need = {i for i in range(idx.n) if ((a[idx.first[i]:idx.first[i] + idx.count[i]]["X"] >= lo[0]) & (a[idx.first[i]:idx.first[i] + idx.count[i]]["X"] < hi[0])
                                           & (a[idx.first[i]:idx.first[i] + idx.count[i]]["Y"] >= lo[1]) & (a[idx.first[i]:idx.first[i] + idx.count[i]]["Y"] < hi[1])).any()}
        assert need <= ids, "a block holding points inside the window must always be selected"
        assert ids <= set(idx.select(lo, hi).tolist()) | ids


def make_diagonal(path, n=200_000, seed=5):
    """Points along a diagonal band, sorted by Y: every block's X/Y box is mostly empty, so the box alone over-selects."""
    rng = np.random.default_rng(seed)
    Y = np.sort(rng.integers(0, 400_000, n))
    X = np.clip((Y * 0.7 + rng.normal(0, 4000, n)).astype(np.int64), 0, 299_999)
    hdr = laspy.LasHeader(point_format=3, version="1.2")
    hdr.scales, hdr.offsets = np.array([1e-3] * 3), np.array([389_000.0, 5_881_000.0, -10.0])
    las = laspy.LasData(hdr)
    las.X, las.Y, las.Z = X.astype(np.int32), Y.astype(np.int32), rng.integers(0, 1000, n).astype(np.int32)
    las.write(str(path), do_compress=True)
    return path


def test_occupancy_skips_blocks_whose_points_miss_the_window(tmp_path):
    p = make_diagonal(tmp_path / "diag.laz")
    src = LazSource(p, index="build", cache_dir=tmp_path)
    idx = src.index
    box_only = ChunkIndex(idx.first, idx.count, idx.lo, idx.hi, idx.meta, None)
    lo, hi = (140_000, 100_000), (150_000, 110_000)                     # inside block 1's box, far from the diagonal
    assert len(box_only.select(lo, hi)) >= 1 and len(idx.select(lo, hi)) == 0
    b = src.window(int_bounds=(lo, hi))
    assert len(b) == len(oracle(p, lo, hi)) == 0 and b.info["blocks_read"] == 0 and b.info["points_decoded"] == 0
    rng = np.random.default_rng(3)
    saved = 0
    for _ in range(25):
        x, y = rng.integers(0, 300_000), rng.integers(0, 400_000)
        lo, hi = (x, y), (x + rng.integers(1, 40_000), y + rng.integers(1, 40_000))
        got = src.window(int_bounds=(lo, hi))
        want = oracle(p, lo, hi)
        assert len(got) == len(want) and same_points(got.array, want, src.header)
        a, b_ = box_only.select(lo, hi), idx.select(lo, hi)
        assert set(b_.tolist()) <= set(a.tolist()), "the bitmap only ever removes blocks"
    for i in range(idx.n):                                               # the far-X / low-Y corner of every block's box is off the diagonal
        lo = (int(idx.hi[i, 0]) - 8_000, int(idx.lo[i, 1]))
        hi = (int(idx.hi[i, 0]) + 1, int(idx.lo[i, 1]) + 8_000)
        saved += int(i in box_only.select(lo, hi)) - int(i in idx.select(lo, hi))
        assert len(src.window(int_bounds=(lo, hi))) == len(oracle(p, lo, hi))
    assert saved >= 3, f"the bitmap should skip the empty corner of most blocks, skipped {saved} of {idx.n}"


def test_old_index_without_bitmap_still_works(files, sources, tmp_path):
    idx = sources["tiles"].index
    old = ChunkIndex(idx.first, idx.count, idx.lo, idx.hi, {k: v for k, v in idx.meta.items() if k != "occ_grid"}, None)
    p = old.save(tmp_path / "old.lli.npz")
    back = ChunkIndex.load(p)
    assert back.occ is None
    box = (389_000.0 + 20, 5_881_000.0 + 20, 389_000.0 + 90, 5_881_000.0 + 90)
    src = LazSource(files["tiles"], index=p)
    got = src.window(box)
    assert same_points(got.array, sources["tiles"].window(box).array, src.header)


# --------------------------------------------------------------------------------------------------------------- windows
@pytest.mark.parametrize("key", ["y", "tiles", "random", "plain", "pf0", "pf1", "pf2", "pf3", "pf6", "pf7", "pf8"])
def test_window_equals_brute_force(files, sources, key):
    src = sources[key]
    for k, box in enumerate(random_windows(src, hash(key) % 1000)):
        lo, hi, _ = src.int_box(box)
        got = src.window(box)
        want = oracle(files[key], lo, hi)
        assert got.array.dtype == want.dtype and len(got) == len(want), f"{key} window {k} {box}: {len(got)} vs {len(want)} points"
        assert same_points(got.array, want, src.header), f"{key} window {k} {box}"


def test_z_limits(files, sources):
    src = sources["y"]
    box = (389_050.0, 5_881_050.0, 389_250.0, 5_881_300.0)
    lo, hi, zi = src.int_box(box, z=(0.0, 20.0))
    got = src.window(box, z=(0.0, 20.0))
    assert same_points(got.array, oracle(files["y"], lo, hi, zi), src.header) and 0 < len(got) < len(src.window(box))


def test_integer_bounds_and_whole_file(files, sources):
    src = sources["tiles"]
    got = src.window(int_bounds=((10_000, 20_000), (60_000, 90_000)))
    assert same_points(got.array, oracle(files["tiles"], (10_000, 20_000), (60_000, 90_000)), src.header)
    every = src.window((-1e9, -1e9, 1e9, 1e9))
    assert len(every) == len(src) and every.checksum() == Batch(whole(files["tiles"]), src.header).checksum()


def test_edge_points_belong_to_exactly_one_of_two_adjacent_windows(files, sources):
    src = sources["tiles"]
    cut = int(np.sort(whole(files["tiles"])["X"])[115_000])                                       # an integer X on which points exist
    left = src.window(int_bounds=((-1, 0), (cut, 400_000)))
    right = src.window(int_bounds=((cut, 0), (300_001, 400_000)))
    assert len(left) + len(right) == len(src) and not (left.array["X"] >= cut).any() and not (right.array["X"] < cut).any()
    assert (whole(files["tiles"])["X"] == cut).sum() > 0 and (right.array["X"] == cut).sum() == (whole(files["tiles"])["X"] == cut).sum()


def test_sorted_files_read_few_blocks_unsorted_read_all(sources):
    box = (389_000.0 + 10, 5_881_000.0 + 5, 389_000.0 + 290, 5_881_000.0 + 70)               # a stripe near the bottom of the scene
    b = sources["y"].window(box)
    assert b.info["blocks_read"] <= 2 < b.info["blocks_total"] and b.info["points_decoded"] <= 100_000 and len(b) > 0
    r = sources["random"].window(box)
    assert r.info["blocks_read"] == r.info["blocks_total"]                                      # correct, just not faster
    t = sources["tiles"].window((389_000.0 + 10, 5_881_000.0 + 10, 389_000.0 + 40, 5_881_000.0 + 40))
    assert t.info["blocks_read"] < t.info["blocks_total"]


def test_no_index_scan_gives_the_same_points(files, sources):
    scan = LazSource(files["tiles"], index="none")
    box = (389_000.0 + 20, 5_881_000.0 + 20, 389_000.0 + 120, 5_881_000.0 + 90)
    a, b = scan.window(box), sources["tiles"].window(box)
    assert a.info.get("scan") is True and scan.index is None and same_points(a.array, b.array, scan.header)


def test_to_int_is_exact_on_grid_values_and_ceils_between():
    for scale, off in ((1e-4, 5881754.0), (1e-3, 389000.0), (0.01, -13.0)):
        n = np.random.default_rng(1).integers(-10**6, 10**7, 400)
        for v in n:
            assert to_int(float(v) * scale + off, scale, off) == v
            assert to_int(float(v) * scale + off + 0.4 * scale, scale, off) == v + 1
            assert to_int(float(v) * scale + off - 0.4 * scale, scale, off) == v


# ---------------------------------------------------------------------------------------------------- stale / damaged index
def test_stale_index_is_refused_and_rebuild_fixes_it(files, tmp_path):
    f = tmp_path / "s.laz"
    shutil.copy(files["y"], f)
    cache = tmp_path / "c"
    s = LazSource(f, index="build", cache_dir=cache)
    assert s.index is not None and s.verify_index()["ok"]
    side = s.index_file
    with open(f, "r+b") as fh:                                   # change the last bytes of the file: size same, content different
        fh.seek(-16, 2)
        fh.write(b"\xff" * 16)
    with pytest.raises(ChunkIndexError):
        ChunkIndex.load(side).check_against(f)
    s2 = LazSource(f, index="auto", cache_dir=cache)             # a different fingerprint means a different sidecar name: no index, a scan
    assert s2.index is None
    renamed = tmp_path / "renamed.laz"
    shutil.copy(files["y"], renamed)                             # the index follows the content: an identical copy under another name is accepted
    assert LazSource(renamed, index=side, cache_dir=cache).index is not None
    with pytest.raises(ChunkIndexError):                         # an index of a different file, passed by path, is refused
        LazSource(files["tiles"], index=side, cache_dir=cache).index


def test_damaged_and_wrong_version_index(sources, tmp_path):
    bad = tmp_path / "bad.lli.npz"
    bad.write_bytes(b"not an npz")
    with pytest.raises(ChunkIndexError):
        ChunkIndex.load(bad)
    idx = sources["y"].index
    other = ChunkIndex(idx.first, idx.count, idx.lo, idx.hi, {**idx.meta, "index_version": 99})
    other.save(tmp_path / "v99.lli.npz")
    with pytest.raises(ChunkIndexError, match="rebuild"):
        ChunkIndex.load(tmp_path / "v99.lli.npz")


def test_index_build_is_resumable_by_force_and_idempotent(files, tmp_path):
    s = LazSource(files["y"], index="none", cache_dir=tmp_path)
    a = s.build_index()
    t0 = a.meta["created"]
    b = s.build_index()
    assert b.meta["created"] == t0                                # existing valid sidecar is reused
    c = s.build_index(force=True)
    assert np.array_equal(a.lo, c.lo) and np.array_equal(a.hi, c.hi)


def test_source_is_never_modified(files, sources):
    before = {k: (p.stat().st_size, p.stat().st_mtime_ns) for k, p in files.items()}
    for k, s in sources.items():
        s.window((389_000.0, 5_881_000.0, 389_100.0, 5_881_100.0))
    assert before == {k: (p.stat().st_size, p.stat().st_mtime_ns) for k, p in files.items()}


# ----------------------------------------------------------------------------------------------------------------- Batch
@pytest.mark.parametrize("key", ["y", "pf3", "pf6", "pf8", "plain"])
def test_writers_round_trip_losslessly(sources, key):
    src = sources[key]
    b = src.window((389_000.0 + 30, 5_881_000.0 + 40, 389_000.0 + 200, 5_881_000.0 + 260))
    assert len(b) > 100
    for data, suffix in ((b.to_las_bytes(), "las"), (b.to_laz_bytes(), "laz")):
        las = laspy.read(io.BytesIO(data))
        assert np.array_equal(canon(las.points.array), canon(b.array)), (key, suffix)
        assert str(las.header.version) == str(src.header.version) and las.header.point_format.id == src.header.point_format.id
        assert np.array_equal(las.header.scales, src.header.scales) and np.array_equal(las.header.offsets, src.header.offsets)
        assert las.header.parse_crs().to_epsg() == 25832
        assert (las.header.mins <= las.xyz.min(axis=0) + 1e-9).all() and (las.header.maxs >= las.xyz.max(axis=0) - 1e-9).all()
    assert b.to_laz_bytes()[:4] == b"LASF" and len(b.to_laz_bytes()) < len(b.to_las_bytes())


def test_save_to_disk_is_explicit(sources, tmp_path):
    b = sources["y"].window((389_000.0, 5_881_000.0, 389_050.0, 5_881_050.0))
    p = b.save(tmp_path / "x.laz")
    q = b.save(tmp_path / "x.las")
    assert np.array_equal(canon(whole(p)), canon(b.array)) and np.array_equal(canon(whole(q)), canon(b.array))


def test_float32_needs_a_local_origin(sources):
    b = sources["y"].window((389_000.0, 5_881_000.0, 389_300.0, 5_881_400.0))
    exact = b.xyz()
    naive = exact.astype(np.float32).astype(np.float64)
    local, origin = b.xyz_local()
    back = local.astype(np.float64) + origin
    assert local.dtype == np.float32 and np.abs(back - exact).max() < 1e-3                       # local float32 is precise to a millimetre
    assert np.abs(naive - exact).max() > 0.1                                                      # absolute float32 at northing 5.88e6 is not
    assert np.array_equal(b.ints * b.scales + b.offsets, exact)


def test_accessors_and_selection(sources):
    b = sources["pf7"].window((389_000.0 + 10, 5_881_000.0 + 10, 389_000.0 + 100, 5_881_000.0 + 100))
    assert b.field("intensity").shape == (len(b),) and "red" in b.dimensions and b.field("classification").max() <= 6
    sub = b.take(b.field("classification") == 2)
    assert 0 < len(sub) < len(b) and (sub.field("classification") == 2).all()
    lo, hi = b.extent_int()
    xmin, ymin, zmin, xmax, ymax, zmax = b.bounds()
    assert np.isclose(xmin, lo[0] * b.scales[0] + b.offsets[0]) and xmax >= xmin
    both = Batch.concat([b[:10], b[10:]])
    assert np.array_equal(both.array, b.array)
    with pytest.raises(ValueError):
        Batch.concat([b, sources["pf3"].window((389_000.0, 5_881_000.0, 389_300.0, 5_881_400.0))])


def test_checksum_is_order_independent_and_sensitive(sources):
    b = sources["y"].window((389_000.0 + 10, 5_881_000.0 + 10, 389_000.0 + 100, 5_881_000.0 + 100))
    shuffled = Batch(np.random.default_rng(0).permutation(b.array), b.header)
    assert shuffled.checksum() == b.checksum() == b.canonical().checksum()
    changed = b.take(slice(None))
    changed.array["intensity"][5] ^= 1
    assert changed.checksum() != b.checksum()


def test_empty_batch_is_a_valid_batch(sources):
    e = sources["y"].window((0.0, 0.0, 1.0, 1.0))
    assert len(e) == 0 and e.xyz().shape == (0, 3) and e.to_las_bytes()[:4] == b"LASF" and e.checksum()[0] == 0
    assert laspy.read(io.BytesIO(e.to_laz_bytes())).header.point_count == 0
    with pytest.raises(ValueError):
        e.extent_int()


def test_decode_limit_counts_the_points_of_the_candidate_blocks_and_is_inclusive(sources):
    src = sources["tiles"]
    x0, y0, _, _ = src.extent_m()
    bx = (x0 + 0.5, y0 + 5.0, x0 + 2.5, y0 + 30.0)
    lo, hi, zi = src.int_box(bx)
    need = int(src.index.count[src.index.select(lo, hi, zi)].sum())
    assert need > 0
    assert len(src.window(bx, max_decode=need)) > 0, "a window that needs exactly the limit is allowed"
    with pytest.raises(WindowTooLarge) as e:
        src.window(bx, max_decode=need - 1)
    assert e.value.need == need and e.value.limit == need - 1


def test_a_forked_child_reads_after_the_parent_did_without_hanging(sources):
    """lazrs decodes several chunks on a thread pool that does not survive fork: a child forked after the parent's multi-chunk read used to hang
    in its first multi-chunk read (torch DataLoader workers and multiprocessing fork by default on Linux)."""
    import multiprocessing as mp
    from laz_loader import lasio
    src = sources["tiles"]
    whole = (-1e9, -1e9, 1e9, 1e9)
    assert src.index is not None and len(src.index.first) > 3
    want = src.window(whole).checksum()                       # the parent decodes many chunks first
    ctx = mp.get_context("fork")
    q = ctx.Queue()

    def child():
        q.put((src.window(whole).checksum(), lasio._IN_FORKED_CHILD))

    p = ctx.Process(target=child)
    p.start()
    p.join(90)
    hung = p.is_alive()
    if hung:
        p.kill()
        p.join()
    assert not hung, "the forked child hung in its first multi-chunk read"
    got, flagged = q.get(timeout=10)
    assert got == want and flagged, "the child reads the same points, using the single-threaded decoder"
    assert not lasio._IN_FORKED_CHILD, "the main process keeps the parallel decoder"
