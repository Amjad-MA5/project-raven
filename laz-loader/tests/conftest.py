"""Shared fixtures: small synthetic sources (LAS 1.4, point format 7, EPSG:25832) with uneven density along Y.

Run the suite from this directory:   python -m pytest tests -q
No partner data and no network are needed; every test works on files it writes into pytest's temporary directories.
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in (str(ROOT), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

from synth import make_laz  # noqa: E402
from laz_loader import crop as crop_mod, plan as plan_mod  # noqa: E402


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: starts worker processes or other slow machinery")


def quiet(*_a, **_k):
    """A log function that prints nothing."""


# (y_lo_int, y_hi_int, weight): a dense middle, a thin top and a sparse bottom, so the bands cannot all look alike
SEGMENTS = ((0, 20_000, 1.0), (20_000, 50_000, 3.0), (50_000, 60_000, 0.5))


@pytest.fixture(scope="session")
def source(tmp_path_factory):
    """60 000 points; the name has a space on purpose."""
    return make_laz(tmp_path_factory.mktemp("src") / "Scene A.laz", n=60_000, seed=7, y_segments=SEGMENTS, crs=True)


@pytest.fixture(scope="session")
def _built_run(tmp_path_factory, source):
    out = tmp_path_factory.mktemp("run") / "out"
    plan_mod.write_plan(plan_mod.make_plan(source, max_points=15_000, log=quiet), out)
    crop_mod.crop(source, out, "all", log=quiet)
    return out


@pytest.fixture()
def run_dir(tmp_path, _built_run):
    """A private copy of a finished run (plan, 4+ pieces, manifest) that a test may damage."""
    dst = tmp_path / "out"
    shutil.copytree(_built_run, dst)
    return dst


# ---- sources shared by the library tests (built once per run): every point format, three spatial orders, plain LAS -------------------
@pytest.fixture(scope="session")
def files(tmp_path_factory):
    from synth_formats import FORMATS, make_any
    d = tmp_path_factory.mktemp("sources")
    out = {"y": make_any(d / "y.laz", order="y", seed=0), "tiles": make_any(d / "tiles.laz", order="tiles", seed=1),
           "random": make_any(d / "random.laz", order="random", seed=2),
           "plain": make_any(d / "plain.las", n=130_000, point_format=3, version="1.2", compress=False, order="y", seed=3)}
    for pf, ver in FORMATS:
        out[f"pf{pf}"] = make_any(d / f"pf{pf}.laz", n=120_000, point_format=pf, version=ver, order="tiles", seed=10 + pf)
    return out


@pytest.fixture(scope="session")
def cache(tmp_path_factory):
    return tmp_path_factory.mktemp("index-cache")


@pytest.fixture(scope="session")
def sources(files, cache):
    from laz_loader import LazSource
    return {k: LazSource(p, index="build", cache_dir=cache) for k, p in files.items()}

