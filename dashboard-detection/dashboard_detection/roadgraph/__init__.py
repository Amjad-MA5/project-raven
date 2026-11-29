"""One corridor-wide road graph: batch build from an orthophoto, loaded by the dashboard.

``build(...)`` runs the offline pipeline and ``RoadGraph.load(folder)`` reads its output.
Both are imported on first use: :mod:`dashboard_detection.road_tracking.turns` shares ``roadgraph.skeleton``,
so importing this package must not import the pipeline.
"""
from __future__ import annotations

__all__ = ["build", "RoadGraph"]


def __getattr__(name: str):
    if name == "build":
        from .pipeline import build
        return build
    if name == "RoadGraph":
        from .roads import RoadGraph
        return RoadGraph
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
