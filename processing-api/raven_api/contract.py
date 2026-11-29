"""The API contract with Raven: stage ids, the job request, and the measurement file a job returns.

The measurement file is the one Raven already reads ("Input format for the processing team" in the root
README); :func:`measurement_set` writes it, so a pipeline only fills in :class:`Row` objects.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

from .fingerprint import is_fingerprint

API_VERSION = 1

# Raven shows these steps while a job runs. The service reports all but "check": Raven runs its 15 checks
# itself once the measurements arrive.
STAGES = ("read", "align", "ground", "detect", "design", "measure", "match", "check")
SERVICE_STAGES = STAGES[:-1]
KINDS = ("elevation", "orthophoto")
UNITS = ("m3", "m2", "m", "Stk", "t")
DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
OZ = re.compile(r"^[0-9A-Za-z]+(\.[0-9A-Za-z]+)*$")


class ApiError(Exception):
    """An error the client sees as ``{"error": {"code", "message", "details"}}`` with an HTTP status."""

    def __init__(self, status: int, code: str, message: str, details: object = None):
        super().__init__(message)
        self.status, self.code, self.message, self.details = status, code, message, details

    def body(self) -> dict:
        error = {"code": self.code, "message": self.message}
        if self.details is not None:
            error["details"] = self.details
        return {"error": error}


def _bad(message: str, details: object = None) -> ApiError:
    return ApiError(400, "bad_request", message, details)


@dataclass(frozen=True)
class RasterRef:
    fingerprint: str
    file_name: str
    size_bytes: int


@dataclass(frozen=True)
class FlightSpec:
    date: str
    elevation: RasterRef | None = None
    orthophoto: RasterRef | None = None

    def rasters(self) -> dict[str, RasterRef]:
        return {k: r for k, r in (("elevation", self.elevation), ("orthophoto", self.orthophoto)) if r}


@dataclass(frozen=True)
class ContractItem:
    oz: str
    short_text: str
    unit: str
    qty: float
    atv: str


@dataclass(frozen=True)
class JobRequest:
    previous: FlightSpec
    current: FlightSpec
    project_name: str
    project_number: str
    items: tuple[ContractItem, ...]
    options: dict = field(default_factory=dict)

    def flights(self) -> dict[str, FlightSpec]:
        return {"previous": self.previous, "current": self.current}

    def item(self, oz: str) -> ContractItem | None:
        return next((i for i in self.items if i.oz == oz), None)


def _str(value, name: str, limit: int = 500) -> str:
    if value is None:
        return ""
    if not isinstance(value, str) or len(value) > limit:
        raise _bad(f"{name} must be a text of at most {limit} characters")
    return value


def _raster(value, where: str) -> RasterRef | None:
    if value is None:
        return None
    if not isinstance(value, dict):
        raise _bad(f"{where} must be an object")
    fp = value.get("fingerprint")
    if not is_fingerprint(fp):
        raise _bad(f"{where}.fingerprint must look like v1:<size>:<sha256>")
    size = value.get("size_bytes", int(fp.split(":")[1]))
    if isinstance(size, bool) or not isinstance(size, int) or size < 0:
        raise _bad(f"{where}.size_bytes must be a whole number")
    return RasterRef(fp, _str(value.get("file_name"), f"{where}.file_name"), size)


def _flight(value, slot: str) -> FlightSpec:
    if not isinstance(value, dict):
        raise _bad(f"flights.{slot} is missing")
    date = value.get("date", "")
    if date and (not isinstance(date, str) or not DATE.match(date)):
        raise _bad(f"flights.{slot}.date must be YYYY-MM-DD")
    flight = FlightSpec(date or "", _raster(value.get("elevation"), f"flights.{slot}.elevation"),
                        _raster(value.get("orthophoto"), f"flights.{slot}.orthophoto"))
    if not flight.rasters():
        raise _bad(f"flights.{slot} names no GeoTIFF")
    return flight


def _item(value, index: int) -> ContractItem:
    where = f"contract.items[{index}]"
    if not isinstance(value, dict):
        raise _bad(f"{where} must be an object")
    oz = value.get("oz")
    if not isinstance(oz, str) or not OZ.match(oz) or len(oz) > 40:
        raise _bad(f"{where}.oz must be an item number such as 01.0030")
    qty = value.get("qty", 0)
    if isinstance(qty, bool) or not isinstance(qty, (int, float)) or not math.isfinite(qty):
        raise _bad(f"{where}.qty must be a number")
    return ContractItem(oz, _str(value.get("short_text"), f"{where}.short_text"),
                        _str(value.get("unit"), f"{where}.unit", 20), float(qty), _str(value.get("atv"), f"{where}.atv", 40))


def parse_job_request(data) -> JobRequest:
    if not isinstance(data, dict):
        raise _bad("the body must be a JSON object")
    flights = data.get("flights")
    if not isinstance(flights, dict):
        raise _bad("flights is missing")
    contract = data.get("contract") or {}
    if not isinstance(contract, dict):
        raise _bad("contract must be an object")
    project = contract.get("project") or {}
    if not isinstance(project, dict):
        raise _bad("contract.project must be an object")
    items = contract.get("items") or []
    if not isinstance(items, list) or len(items) > 5000:
        raise _bad("contract.items must be a list of at most 5000 items")
    options = data.get("options") or {}
    if not isinstance(options, dict):
        raise _bad("options must be an object")
    previous, current = _flight(flights.get("previous"), "previous"), _flight(flights.get("current"), "current")
    if previous.date and current.date and previous.date >= current.date:
        raise _bad("the previous flight must be older than the current one")
    return JobRequest(previous, current, _str(project.get("name"), "contract.project.name"),
                      _str(project.get("number"), "contract.project.number"),
                      tuple(_item(v, i) for i, v in enumerate(items)), options)


@dataclass
class Row:
    """One contract item on one road section, as the pipeline measured it."""

    oz: str
    unit: str
    station_from: float
    station_to: float
    qty_cumulative: float
    qty_previous: float | None = None
    side: str = "B"
    uncertainty: float | None = None
    method: str = ""
    atv: str = ""
    evidence_ref: str = ""
    status: str = "ok"
    note: str = ""
    id: str = ""


def _round(value: float) -> float:
    """Raven holds quantities in thousandths."""
    return round(float(value), 3)


def measurement_set(request: JobRequest, rows: list[Row], quality: dict | None = None,
                    processing: dict | None = None) -> dict:
    """The measurement file Raven reads, from the request's project and dates and the measured rows."""
    out = []
    for n, row in enumerate(rows, start=1):
        if row.unit not in UNITS:
            raise ValueError(f"row {n}: unit {row.unit!r} is not one of {UNITS}")
        if row.side not in ("L", "R", "B") or row.status not in ("ok", "check"):
            raise ValueError(f"row {n}: side must be L, R or B and status ok or check")
        record = {
            "id": row.id or f"m-{n:04d}",
            "oz": row.oz,
            "unit": row.unit,
            "station_from": _round(row.station_from),
            "station_to": _round(row.station_to),
            "side": row.side,
            "qty_cumulative": _round(row.qty_cumulative),
            "method": row.method,
            "atv": row.atv or (request.item(row.oz).atv if request.item(row.oz) else ""),
            "evidence_ref": row.evidence_ref,
            "status": row.status,
            "note": row.note,
        }
        if row.qty_previous is not None:
            record["qty_previous"] = _round(row.qty_previous)
            record["qty_period"] = _round(row.qty_cumulative - row.qty_previous)
        if row.uncertainty is not None:
            record["uncertainty"] = _round(row.uncertainty)
        out.append(record)
    result = {
        "project": {"name": request.project_name, "number": request.project_number},
        "flights": {"previous": request.previous.date, "current": request.current.date},
        "measurements": out,
    }
    if quality:
        result["quality"] = {k: v for k, v in quality.items() if v is not None}
    if processing:
        result["processing"] = processing
    return result
