"""Identity of a large file without reading it whole.

Raven computes the same value in the browser from a file the user picks
(``frontend/src/lib/processing/fingerprint.ts``), so a job can name a GeoTIFF that already lies on this
machine without uploading it. Both sides share test vectors; change them together.

``v1:<size>:<sha256>``. Files up to 4 MiB are hashed whole. Larger files are hashed over their first MiB,
15 samples of 64 KiB spread evenly between, and their last MiB: about 3 MiB read for any size. Head and tail
alone are not enough: two uncompressed rasters of the same extent can share header and edges and differ only
in the middle. Two files can still collide if they differ only between samples, so the catalog refuses a
fingerprint that two of its files share.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

VERSION = "v1"
WHOLE = 4 << 20       # hashed whole up to this size
EDGE = 1 << 20        # head and tail of larger files
SAMPLE = 64 << 10     # each sample in between
SAMPLES = 15


def ranges(size: int) -> list[tuple[int, int]]:
    """The (offset, length) pieces hashed, in order."""
    if size <= WHOLE:
        return [(0, size)]
    middle = [((k * (size - SAMPLE)) // (SAMPLES + 1), SAMPLE) for k in range(1, SAMPLES + 1)]
    return [(0, EDGE), *middle, (size - EDGE, EDGE)]


def fingerprint(path: str | Path) -> str:
    path = Path(path)
    size = path.stat().st_size
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for offset, length in ranges(size):
            f.seek(offset)
            digest.update(f.read(length))
    return f"{VERSION}:{size}:{digest.hexdigest()}"


def fingerprint_bytes(data: bytes) -> str:
    digest = hashlib.sha256()
    for offset, length in ranges(len(data)):
        digest.update(data[offset:offset + length])
    return f"{VERSION}:{len(data)}:{digest.hexdigest()}"


def is_fingerprint(value: object) -> bool:
    if not isinstance(value, str):
        return False
    parts = value.split(":")
    return (len(parts) == 3 and parts[0] == VERSION and parts[1].isdigit()
            and len(parts[2]) == 64 and all(c in "0123456789abcdef" for c in parts[2]))
