"""CopcSource: read windows and levels of detail from a COPC file (a .laz whose points are stored in an octree) with PDAL's readers.copc.

For plain .laz use LazSource. LazSource also works on COPC files (through its chunk index); CopcSource adds what only the octree gives: `resolution`,
the coarsest spacing in metres you accept, so a wide window can be read as a thin overview (levels of detail).
"""
from __future__ import annotations

import json
from pathlib import Path

import laspy
import numpy as np

from . import index as index_mod
from . import lasio
from .batch import Batch
from .pdal_tools import PdalError, _pdal, first_array, records_from_pdal
from .source import to_int


class CopcSource:
    def __init__(self, path):
        self.path = Path(path).expanduser().resolve()
        if not index_mod.layout(self.path)["copc"]:
            raise PdalError(f"{self.path.name} is not a COPC file (no COPC info record); use LazSource, or build one with `ll copc`")
        self.info = lasio.inspect(self.path)
        with lasio.open_laz(self.path) as f:
            self.header = lasio.header_template(f.header)
        self.scale = np.array(self.info["scale"])
        self.offset = np.array(self.info["offset"])

    def __len__(self) -> int:
        return self.info["points"]

    def __repr__(self) -> str:
        return f"CopcSource({self.path.name}, {self.info['points']:,} points)"

    def window(self, bounds, *, z=None, resolution: float | None = None) -> Batch:
        """Points with x0 <= x < x1, y0 <= y < y1 (metres; optional z=(z0, z1)), with the same half-open rule on the stored integers as LazSource.window.

        resolution=None reads every point of the window; resolution=r reads only the octree levels whose point spacing is at least r metres (an overview).
        """
        x0, y0, x1, y1 = bounds
        sx, sy, sz = self.scale
        pad = f"([{x0 - sx},{x1 + sx}],[{y0 - sy},{y1 + sy}]" + (f",[{z[0] - sz},{z[1] + sz}]" if z else "") + ")"   # PDAL's box is inclusive: read a hair more, cut exactly below
        stage = {"type": "readers.copc", "filename": str(self.path), "bounds": pad, "nosrs": True}
        if resolution:
            stage["resolution"] = float(resolution)
        pipe = _pdal().Pipeline(json.dumps([stage]))
        try:
            pipe.execute()
        except RuntimeError as e:
            raise PdalError(f"PDAL could not read {self.path.name}: {e}") from e
        lo = (to_int(x0, sx, self.offset[0]), to_int(y0, sy, self.offset[1]))
        hi = (to_int(x1, sx, self.offset[0]), to_int(y1, sy, self.offset[1]))
        info = {"source": self.path.name, "copc": True, "resolution": resolution, "window_int": [list(map(int, lo)), list(map(int, hi))]}
        raw = first_array(pipe)
        if raw is None:                                                      # no point in the window: PDAL returns no array at all
            return Batch.empty(self.header, info)
        arr = records_from_pdal(raw, self.header)
        m = (arr["X"] >= lo[0]) & (arr["X"] < hi[0]) & (arr["Y"] >= lo[1]) & (arr["Y"] < hi[1])
        if z is not None:
            zl, zh = to_int(z[0], sz, self.offset[2]), to_int(z[1], sz, self.offset[2])
            m &= (arr["Z"] >= zl) & (arr["Z"] < zh)
        return Batch(np.array(arr[m], copy=True), self.header, info)
