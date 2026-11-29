"""Draft invoices from a measured road area, through the processing API's contract and billing code.

A measurement taken on the map (``RoadAreaCalculation.outline``) becomes a measurement file in Raven's input
format (``raven_api.contract``), which ``raven_api.invoice`` prices with the contract bill. The browser names a
measurement by its id and never sends a quantity. Invoices are held in memory only.
"""
from __future__ import annotations

import json
import secrets
import threading
from collections import OrderedDict
from datetime import date
from pathlib import Path

from raven_api.boq import BoQ, normalize_unit
from raven_api.contract import ContractItem, FlightSpec, JobRequest, Row, measurement_set
from raven_api.invoice import fixed, make_invoice, write_html, write_x89

from .area import MIN_HOLE_M2, OUTLINE_TOLERANCE_M

EXAMPLE_CONTRACT = Path(__file__).resolve().parents[2] / "processing-api/examples/K158_LV_Beispiel.X86"
BASES = ("total", "new")
KEEP = 50
FILES = {"invoice.html": "text/html; charset=utf-8", "invoice.x89": "application/xml; charset=utf-8",
         "measurement.json": "application/json", "area.geojson": "application/geo+json"}


class Invoicing:
    def __init__(self, boq: BoQ, area, earlier_date: str = "", latest_date: str = ""):
        self.boq, self.area = boq, area
        self.earlier_date, self.latest_date = earlier_date, latest_date
        self.example = Path(boq.source).name == EXAMPLE_CONTRACT.name
        self._invoices: OrderedDict[str, dict[str, bytes]] = OrderedDict()
        self._lock = threading.Lock()

    def _area_items(self) -> list:
        return [i for i in self.boq.items() if normalize_unit(i.unit) == "m2" and i.unit_price > 0]

    def contract(self) -> dict:
        """What the page offers: the contract items billed by area."""
        return {"source": self.boq.source, "example": self.example, "project": self.boq.project_name,
                "currency": self.boq.currency, "vat_percent": self.boq.vat_percent,
                "items": [{"oz": i.oz, "short_text": i.short_text, "unit_price": i.unit_price}
                          for i in self._area_items()]}

    def create(self, payload) -> dict:
        """``{measurement_id, items: [oz], basis: "total"|"new", number, date?, confirmed: true}``."""
        if not isinstance(payload, dict):
            raise ValueError("the request must be a JSON object")
        if payload.get("confirmed") is not True:
            raise ValueError("confirm that you checked the outline on the map")
        basis = payload.get("basis")
        if basis not in BASES:
            raise ValueError("basis must be total or new")
        chosen = payload.get("items")
        offered = {i.oz: i for i in self._area_items()}
        if not isinstance(chosen, list) or not chosen or not all(isinstance(oz, str) and oz in offered
                                                                for oz in chosen):
            raise ValueError("choose at least one contract item billed in m²")
        record = self.area.measurement(payload.get("measurement_id"))
        if record is None:
            raise ValueError("this measurement is no longer available: click Measure area again")
        change = record["change"]
        measured = (f"outline of the road area detected by {record['method']} (minimum score "
                    f"{record['threshold'] / 100:.2f}) in the orthophoto; polygon within {OUTLINE_TOLERANCE_M:g} m "
                    f"of the mask edge, gaps under {MIN_HOLE_M2:g} m² counted as road")
        if basis == "total":
            quantity, previous, method = round(record["area_m2"], 3), None, f"Area to date: {measured}"
        else:
            if change is None:
                raise ValueError("compare this measurement with the earlier survey first")
            # cumulative - previous must equal the newly detected area to the thousandth
            quantity = round(change["latest_area_m2"], 3)
            previous = round(quantity - round(change["added_area_m2"], 3), 3)
            method = (f"Newly detected road area: pixels detected as road by {record['method']} (minimum score "
                      f"{record['threshold'] / 100:.2f}) in the latest orthophoto and not in the earlier one, "
                      "inside the region between the drawn cuts")
        name = f"{record['id']}.geojson"
        items = [offered[oz] for oz in dict.fromkeys(chosen)]
        request = JobRequest(
            FlightSpec(self.earlier_date), FlightSpec(self.latest_date), self.boq.project_name,
            self.boq.project_number,
            tuple(ContractItem(i.oz, i.short_text, i.unit, i.qty, "") for i in items))
        measurements = measurement_set(
            request, [Row(oz=i.oz, unit="m2", station_from=0, station_to=0, qty_cumulative=quantity,
                          qty_previous=previous, method=method, evidence_ref=name,
                          note="no road axis: area between drawn cuts; unchecked model detection, outline "
                               "confirmed by the user") for i in items],
            processing={"pipeline": "dashboard-area", "simulated": False})
        invoice = make_invoice(self.boq, measurements, basis="cumulative" if basis == "total" else "period",
                               number=payload.get("number"), date=payload.get("date") or date.today().isoformat())

        notices = []
        if self.example:
            notices.append("EXAMPLE CONTRACT: the parties, quantities and unit prices are invented.")
        evidence = [("Method", method), ("Billed on", "area to date" if basis == "total" else "newly detected area"),
                    ("Outlined area, latest survey", f"{record['area_m2']:,.1f} m²"),
                    ("Mask pixels inside the region", f"{record['mask_area_m2']:,.1f} m²")]
        if change is not None:
            evidence += [(f"Two-survey comparison: {label}", f"{change[key]:,.1f} m²") for label, key in (
                ("earlier road area", "earlier_area_m2"), ("latest road area", "latest_area_m2"),
                ("newly detected", "added_area_m2"), ("no longer detected", "removed_area_m2"),
                ("coverage shared by both surveys", "compared_area_m2"))]
        evidence += [("Coordinate system", record["crs"]), ("Evidence file", name), ("Measured at", record["created"])]
        geojson = {"type": "FeatureCollection", "name": record["id"],
                   "crs": {"type": "name", "properties": {"name": record["crs"]}},
                   "features": [{"type": "Feature",
                                 "properties": {"area_m2": record["area_m2"], "method": record["method"],
                                                "survey": self.latest_date},
                                 "geometry": {"type": "Polygon",
                                              "coordinates": [[*r, r[0]] for r in record["rings_world"]]}}]}
        documents = {
            "invoice.html": write_html(invoice, notices=notices, evidence=evidence, rings=record["rings_world"]),
            "invoice.x89": write_x89(invoice),
            "measurement.json": json.dumps(measurements, indent=1, ensure_ascii=False),
            "area.geojson": json.dumps(geojson),
        }
        invoice_id = "inv-" + secrets.token_hex(6)
        with self._lock:
            self._invoices[invoice_id] = {k: v.encode("utf-8") for k, v in documents.items()}
            while len(self._invoices) > KEEP:
                self._invoices.popitem(last=False)
        return {"id": invoice_id, "number": invoice.number, "currency": self.boq.currency, "example": self.example,
                "net": fixed(invoice.net_cents, 2), "vat": fixed(invoice.vat_cents, 2),
                "gross": fixed(invoice.gross_cents, 2),
                "lines": [{"oz": line.item.oz, "qty": fixed(line.qty, 3), "amount": fixed(line.amount_cents, 2)}
                          for line in invoice.lines],
                "files": {file: f"/api/invoice/{invoice_id}/{file}" for file in FILES}}

    def document(self, invoice_id: str, file: str) -> tuple[bytes, str] | None:
        with self._lock:
            body = self._invoices.get(invoice_id, {}).get(file)
        return None if body is None else (body, FILES[file])

