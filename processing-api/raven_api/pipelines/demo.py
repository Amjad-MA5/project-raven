"""A pipeline without a GPU or models, to connect Raven and the service end to end.

It walks every stage with a short pause and returns a prepared measurement file (Raven's K158 example by
default) with the project and flight dates of the request. The result says ``"simulated": true``, and Raven
says so on screen.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from ..contract import SERVICE_STAGES, Row, measurement_set

REPO = Path(__file__).resolve().parents[3]
EXAMPLE = REPO / "frontend" / "public" / "example" / "K158_Aufmass_Beispiel.json"


class DemoPipeline:
    id = "demo"
    name = "Demo (simulated)"
    description = "Walks the stages and returns a prepared measurement file; nothing is measured."
    simulated = True
    stages = SERVICE_STAGES

    def __init__(self, result_file: str | Path | None = None, seconds: float = 12.0, **_):
        self.result_file = Path(result_file) if result_file else EXAMPLE
        self.seconds = float(seconds)

    def run(self, ctx) -> dict:
        steps = 10
        pause = self.seconds / (len(SERVICE_STAGES) * steps)
        for stage in SERVICE_STAGES:
            with ctx.stage(stage):
                for i in range(steps):
                    time.sleep(pause)
                    ctx.progress((i + 1) / steps)
        processing = {"pipeline": self.id, "simulated": True}
        if self.result_file.is_file():
            data = json.loads(self.result_file.read_text(encoding="utf-8"))
            data["project"] = {"name": ctx.request.project_name or data.get("project", {}).get("name", ""),
                               "number": ctx.request.project_number or data.get("project", {}).get("number", "")}
            data["flights"] = {"previous": ctx.request.previous.date, "current": ctx.request.current.date}
            data["processing"] = processing
            return data
        # Without the example file: one made-up row per item, a tenth of the contract quantity.
        rows = [Row(oz=i.oz, unit=i.unit if i.unit in ("m3", "m2", "m", "Stk", "t") else "m2", station_from=0,
                    station_to=100, qty_cumulative=round(i.qty * 0.1) if i.unit == "Stk" else i.qty * 0.1,
                    qty_previous=0, method="demo", note="simulated")
                for i in ctx.request.items]
        return measurement_set(ctx.request, rows, processing=processing)
