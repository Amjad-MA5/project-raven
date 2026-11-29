"""Pipelines: what a job does on this machine. Pick one with ``--pipeline``; add one by registering it here.

A pipeline is any object with ``id``, ``name`` and ``run(ctx) -> dict``. ``run`` walks the stages with
``ctx.stage(...)`` / ``ctx.progress(...)`` / ``ctx.skip(...)`` and returns
``contract.measurement_set(ctx.request, rows, quality, processing)``. Optional attributes: ``description``,
``simulated`` (True when the numbers are not measured) and ``stages`` (the stages it really runs).
"""
from __future__ import annotations

from .demo import DemoPipeline
from .k158 import K158Pipeline

PIPELINES = {"demo": DemoPipeline, "k158": K158Pipeline}
