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
from directlaz import crop as crop_mod, plan as plan_mod  # noqa: E402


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
