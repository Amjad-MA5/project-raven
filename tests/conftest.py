import hashlib
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.synth import make_laz  # noqa: E402
from viz.ingest import config, pipeline  # noqa: E402


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


@pytest.fixture(scope="session")
def store(tmp_path_factory):
    """A throwaway store shared by all tests (the converter and viewer libs are fetched once, by the first `add`)."""
    return config.Store.open(tmp_path_factory.mktemp("viz-store")).ensure()


@pytest.fixture(scope="session")
def laz_dir(tmp_path_factory):
    return tmp_path_factory.mktemp("laz")


@pytest.fixture(scope="session")
def tight(laz_dir):
    """Header box up to 74 micrometres too small on the max sides (the real K158 file is off by up to 24 micrometres)."""
    return make_laz(laz_dir / "Tight_Header.laz", n=100_000, tight_header=True, seed=1)


@pytest.fixture(scope="session")
def valid(laz_dir):
    """Header box exactly equal to the data extent (the case where converter rounding jitters if the header is used as is)."""
    return make_laz(laz_dir / "Valid_Header.laz", n=100_000, tight_header=False, seed=2)


@pytest.fixture(scope="session")
def ingested(store, tight, valid):
    """Both files ingested once, with verification. Source hashes are taken first so tests can prove the sources were never modified."""
    before = {"tight": sha256(tight), "valid": sha256(valid)}
    entries = {"tight": pipeline.add(tight, store, verify=True), "valid": pipeline.add(valid, store, verify=True)}
    return {"entries": entries, "sha_before": before}
