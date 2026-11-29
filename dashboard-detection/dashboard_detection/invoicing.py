"""Draft invoices for counted objects, through the processing API's contract and billing code.

``count`` freezes the objects a method found over the whole road map; ``create`` turns the ones the user kept into
a measurement file in Raven's input format (``raven_api.contract``), which ``raven_api.invoice`` prices with the
contract bill. The browser names a count by its id and the objects by their numbers, and never sends a quantity.
Counts and invoices are held in memory only.
"""
from __future__ import annotations

import json
import math
import secrets
import threading
from collections import OrderedDict
from datetime import date, datetime, timezone
from pathlib import Path

import rasterio
from affine import Affine
from raven_api.boq import BoQ, normalize_unit
from raven_api.contract import ContractItem, FlightSpec, JobRequest, Row, measurement_set
from raven_api.invoice import fixed, make_invoice, write_html, write_x89
from rasterio.warp import transform as project_points
from rasterio.windows import Window

EXAMPLE_CONTRACT = Path(__file__).resolve().parents[2] / "processing-api/examples/K158_LV_Beispiel.X86"
BASES = ("total", "new")
SAME_OBJECT_M = 1.5          # an earlier box of the same class this close (or overlapping) is the same object
KEEP = 50                    # counts and invoices kept
FILES = {"invoice.html": "text/html; charset=utf-8", "invoice.x89": "application/xml; charset=utf-8",
         "measurement.json": "application/json", "objects.geojson": "application/geo+json"}
STATUS = {True: "new", False: "found before", None: "not compared"}


def _centre(b: dict) -> tuple[float, float]:
    return (b["left"] + b["right"]) / 2, (b["bottom"] + b["top"]) / 2


def _same_place(a: dict, b: dict) -> bool:
    overlap = min(a["right"], b["right"]) > max(a["left"], b["left"]) and \
        min(a["top"], b["top"]) > max(a["bottom"], b["bottom"])
    return overlap or math.dist(_centre(a), _centre(b)) <= SAME_OBJECT_M


def match_earlier(latest: list[dict], earlier: list[dict]) -> list[bool]:
    """For each latest box, whether an earlier box of its class is at the same place; each earlier box once."""
    pairs = sorted((math.dist(_centre(a), _centre(b)), i, j)
                   for i, a in enumerate(latest) for j, b in enumerate(earlier)
                   if a["cls"] == b["cls"] and _same_place(a, b))
    found, used = [False] * len(latest), set()
    for _, i, j in pairs:
        if not found[i] and j not in used:
            found[i] = True
            used.add(j)
    return found


def has_imagery(ortho, points: list, crs) -> list[bool]:
    """Whether the raster shows anything at each point (coordinates in ``crs``)."""
    if not points:
        return []
    with rasterio.open(ortho) as src:
        if src.crs != crs:
            points = list(zip(*project_points(crs, src.crs, *zip(*points))))
        out = []
        for point in points:
            col, row = (math.floor(v) for v in (~src.transform) @ point)
            inside = 0 <= col < src.width and 0 <= row < src.height
            out.append(inside and bool(src.dataset_mask(window=Window(col, row, 1, 1))[0, 0]))
        return out


def _remember(store: OrderedDict, key: str, value):
    store[key] = value
    while len(store) > KEEP:
        store.popitem(last=False)


class Invoicing:
    """``transform`` and ``crs`` are those of the latest raster, whose grid the map shows."""

    def __init__(self, boq: BoQ, analyzer, transform: Affine, crs, earlier_date: str = "", latest_date: str = ""):
        self.boq, self.analyzer = boq, analyzer
        self.transform, self.crs = transform, rasterio.crs.CRS.from_user_input(crs)
        self.earlier_date, self.latest_date = earlier_date, latest_date
        self.example = Path(boq.source).name == EXAMPLE_CONTRACT.name
        self._counts: OrderedDict[str, dict] = OrderedDict()
        self._invoices: OrderedDict[str, dict[str, bytes]] = OrderedDict()
        self._lock = threading.Lock()

    def _piece_items(self) -> list:
        return [i for i in self.boq.items() if normalize_unit(i.unit) == "Stk" and i.unit_price > 0]

    def contract(self) -> dict:
        """What the page offers: the contract items billed per piece."""
        return {"source": self.boq.source, "example": self.example, "project": self.boq.project_name,
                "currency": self.boq.currency, "vat_percent": self.boq.vat_percent,
                "items": [{"oz": i.oz, "short_text": i.short_text, "unit_price": i.unit_price}
                          for i in self._piece_items()]}

    # ---- count ---------------------------------------------------------------------------------------------
    def count(self, payload) -> dict:
        """``{model, score}``: the objects of the latest survey at or above ``score``, numbered north to south."""
        if not isinstance(payload, dict):
            raise ValueError("the request must be a JSON object")
        model, score = payload.get("model"), payload.get("score")
        if not isinstance(model, str) or model not in self.analyzer.detectors:
            raise ValueError("unknown detection method")
        if isinstance(score, bool) or not isinstance(score, (int, float)) or not self.analyzer.floor <= score <= 1:
            raise ValueError(f"score must be between {self.analyzer.floor:g} and 1")
        surveys = self.analyzer.snapshot(model)
        latest, earlier = surveys["latest"], surveys.get("earlier")
        if latest["state"] != "done":
            raise ValueError(f"the latest survey is not fully scanned ({latest['tiles_done']} of "
                             f"{latest['tiles_total']} areas): wait until detection is complete")
        boxes = sorted((b for b in latest["boxes"] if b["score"] >= score),
                       key=lambda b: (-_centre(b)[1], _centre(b)[0]))
        new = [None] * len(boxes)
        reason = "there is no earlier survey"
        if earlier is not None:
            reason = "the earlier survey is not fully scanned yet: count again once detection is complete"
            if earlier["state"] == "done":
                reason = ""
                # every earlier box counts, however weak: in doubt an object is not billed as new
                before = match_earlier(boxes, earlier["boxes"])
                shown = has_imagery(earlier["ortho"], [_centre(b) for b in boxes], self.crs)
                new = [False if found else (True if seen else None) for found, seen in zip(before, shown)]
        method = getattr(self.analyzer.detectors[model], "display_name", None) or model
        objects = [{**box, "no": n, "new": flag} for n, (box, flag) in enumerate(zip(boxes, new), start=1)]
        record = {"id": "cnt-" + secrets.token_hex(6), "method": method, "score": float(score), "objects": objects,
                  "compared": not reason, "areas": latest["tiles_total"],
                  "created": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        with self._lock:
            _remember(self._counts, record["id"], record)
        inverse = ~self.transform
        shown = []
        for o in objects:
            (xa, ya), (xb, yb) = inverse @ (o["left"], o["top"]), inverse @ (o["right"], o["bottom"])
            shown.append({"no": o["no"], "cls": o["cls"], "score": o["score"], "new": o["new"],
                          "x0": round(min(xa, xb), 1), "y0": round(min(ya, yb), 1),
                          "x1": round(max(xa, xb), 1), "y1": round(max(ya, yb), 1)})
        return {"count_id": record["id"], "method": method, "score": record["score"], "compared": record["compared"],
                "compare_note": reason, "objects": shown}

    # ---- invoice -------------------------------------------------------------------------------------------
    def create(self, payload) -> dict:
        """``{count_id, items: {class: oz}, exclude: [no], basis: "total"|"new", number, date?, confirmed: true}``."""
        if not isinstance(payload, dict):
            raise ValueError("the request must be a JSON object")
        if payload.get("confirmed") is not True:
            raise ValueError("confirm that you checked the counted objects on the map")
        basis = payload.get("basis")
        if basis not in BASES:
            raise ValueError("basis must be total or new")
        count_id = payload.get("count_id")
        with self._lock:
            record = self._counts.get(count_id) if isinstance(count_id, str) else None
        if record is None:
            raise ValueError("this count is no longer available: count the objects again")
        if basis == "new" and not record["compared"]:
            raise ValueError("this count was not compared with the earlier survey: count again once both are scanned")
        offered = {i.oz: i for i in self._piece_items()}
        mapping = payload.get("items")
        classes = {o["cls"] for o in record["objects"]}
        if not isinstance(mapping, dict) or not mapping or not all(
                cls in classes and isinstance(oz, str) and oz in offered for cls, oz in mapping.items()):
            raise ValueError("assign at least one counted class to a contract item billed per piece")
        exclude = payload.get("exclude", [])
        if not isinstance(exclude, list) or not all(type(n) is int and 1 <= n <= len(record["objects"])
                                                    for n in exclude):
            raise ValueError("exclude must list numbers of counted objects")
        excluded = set(exclude)

        name = f"{record['id']}.geojson"
        counted = (f"objects detected by {record['method']} (minimum score {record['score']:.2f}) on the road map "
                   "of the orthophoto, de-duplicated, less those removed by the user")
        rows, items = [], []
        for oz in dict.fromkeys(mapping.values()):
            names = sorted(cls for cls, target in mapping.items() if target == oz)
            kept = [o for o in record["objects"] if o["cls"] in names and o["no"] not in excluded]
            added = sum(o["new"] is True for o in kept)
            what = f"{', '.join(names)}: {counted}"
            if basis == "new":
                what = (f"{what}. Billed: those with no detection of their class at the same place (overlap or "
                        f"{SAME_OBJECT_M:g} m) in the earlier survey; previous = counted less newly detected")
            items.append(offered[oz])
            rows.append(Row(oz=oz, unit="Stk", station_from=0, station_to=0, qty_cumulative=len(kept),
                            qty_previous=len(kept) - added if basis == "new" else None, method=what,
                            evidence_ref=name, note="no road axis: whole road map; model detections checked by the user"))
        request = JobRequest(
            FlightSpec(self.earlier_date), FlightSpec(self.latest_date), self.boq.project_name,
            self.boq.project_number, tuple(ContractItem(i.oz, i.short_text, i.unit, i.qty, "") for i in items))
        measurements = measurement_set(request, rows, processing={"pipeline": "dashboard-detection",
                                                                  "simulated": False})
        invoice = make_invoice(self.boq, measurements, basis="cumulative" if basis == "total" else "period",
                               number=payload.get("number"), date=payload.get("date") or date.today().isoformat())

        entries, points, features = [], [], []
        for o in record["objects"]:
            oz = mapping.get(o["cls"], "")
            if o["no"] in excluded:
                billed, remark = False, "removed by the user"
            elif not oz:
                billed, remark = False, "class not billed"
            elif basis == "new" and o["new"] is not True:
                billed, remark = False, "not newly detected"
            else:
                billed, remark = True, ""
            x, y = _centre(o)
            points.append((o["no"], x, y, billed))
            entries.append((o["no"], o["cls"], f"{o['score']:.2f}", f"{x:.2f}", f"{y:.2f}", STATUS[o["new"]],
                            oz if billed else "—", remark))
            ring = [[o["left"], o["bottom"]], [o["right"], o["bottom"]], [o["right"], o["top"]],
                    [o["left"], o["top"]], [o["left"], o["bottom"]]]
            features.append({"type": "Feature",
                             "properties": {"no": o["no"], "class": o["cls"], "score": o["score"],
                                            "compared": STATUS[o["new"]], "billed": billed, "oz": oz if billed else None,
                                            "remark": remark},
                             "geometry": {"type": "Polygon", "coordinates": [ring]}})
        notices = []
        if self.example:
            notices.append("EXAMPLE CONTRACT: the parties, quantities and unit prices are invented.")
        evidence = [("Method", record["method"]), ("Minimum score", f"{record['score']:.2f}"),
                    ("Billed on", "all counted objects" if basis == "total" else "newly detected objects"),
                    ("Road areas scanned, latest survey", f"{record['areas']:,}"),
                    ("Objects counted", len(record["objects"])), ("Removed by the user", len(excluded))]
        if record["compared"]:
            evidence += [("Newly detected since the earlier survey", sum(o["new"] is True for o in record["objects"])),
                         ("Not comparable (no earlier imagery)", sum(o["new"] is None for o in record["objects"]))]
        evidence += [("Coordinate system", self.crs.to_string()), ("Evidence file", name),
                     ("Counted at", record["created"])]
        geojson = {"type": "FeatureCollection", "name": record["id"],
                   "crs": {"type": "name", "properties": {"name": self.crs.to_string()}}, "features": features}
        documents = {
            "invoice.html": write_html(invoice, notices=notices, evidence=evidence, points=points, table=(
                "Counted objects", ("No.", "Class", "Score", "East", "North", "Earlier survey", "Billed as", "Remark"),
                entries)),
            "invoice.x89": write_x89(invoice),
            "measurement.json": json.dumps(measurements, indent=1, ensure_ascii=False),
            "objects.geojson": json.dumps(geojson),
        }
        invoice_id = "inv-" + secrets.token_hex(6)
        with self._lock:
            _remember(self._invoices, invoice_id, {k: v.encode("utf-8") for k, v in documents.items()})
        return {"id": invoice_id, "number": invoice.number, "currency": self.boq.currency, "example": self.example,
                "net": fixed(invoice.net_cents, 2), "vat": fixed(invoice.vat_cents, 2),
                "gross": fixed(invoice.gross_cents, 2),
                "lines": [{"oz": line.item.oz, "qty": line.qty // 1000, "amount": fixed(line.amount_cents, 2)}
                          for line in invoice.lines],
                "files": {file: f"/api/invoice/{invoice_id}/{file}" for file in FILES}}

    def document(self, invoice_id: str, file: str) -> tuple[bytes, str, str] | None:
        """``(body, content type, download name)`` or None."""
        with self._lock:
            documents = self._invoices.get(invoice_id)
        if documents is None or file not in documents:
            return None
        name = json.loads(documents["measurement.json"])["measurements"][0]["evidence_ref"] \
            if file == "objects.geojson" else f"{invoice_id}_{file}"
        return documents[file], FILES[file], name
