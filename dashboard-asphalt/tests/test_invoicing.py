"""Measure area, then a draft invoice for it, over the dashboard's invoicing and HTTP API (synthetic masks)."""
from __future__ import annotations

import http.client
import json
import threading

import pytest

from raven_api.boq import read_boq
from raven_dashboard.invoicing import EXAMPLE_CONTRACT, Invoicing
from raven_dashboard.server import make_server

from test_area_outline import down, measure, setup, straight


def measured():
    area = setup(straight(2))
    result = measure(area, [down(100), down(900)], (500, 335))
    return area, result, Invoicing(read_boq(EXAMPLE_CONTRACT), area, "2026-01-15", "2026-11-05")


def request(result, **changes):
    return {"measurement_id": result["measurement_id"], "items": ["02.0040"], "basis": "total",
            "number": "1", "date": "2026-11-29", "confirmed": True, **changes}


def files(invoicing, answer):
    return {name: invoicing.document(answer["id"], name)[0].decode() for name in answer["files"]}


def test_the_invoice_bills_the_area_the_server_measured():
    _, result, invoicing = measured()
    answer = invoicing.create(request(result, area_m2=999999))                  # a quantity sent along is ignored
    quantity = round(result["area_m2"], 3)
    assert float(answer["lines"][0]["qty"]) == pytest.approx(quantity)
    assert float(answer["net"]) == pytest.approx(quantity * 12.4, abs=0.006)
    documents = files(invoicing, answer)
    row = json.loads(documents["measurement.json"])["measurements"][0]
    assert (row["oz"], row["unit"], row["qty_cumulative"]) == ("02.0040", "m2", quantity)
    ring = json.loads(documents["area.geojson"])["features"][0]["geometry"]["coordinates"][0]
    assert ring[0] == ring[-1] and 499000 < ring[0][0] < 501000                 # map coordinates
    assert "EXAMPLE CONTRACT" in documents["invoice.html"] and answer["example"]


def test_newly_detected_area_needs_the_comparison_of_this_selection():
    area, result, invoicing = measured()
    with pytest.raises(ValueError, match="compare this measurement"):
        invoicing.create(request(result, basis="new"))
    key = area.measurement(result["measurement_id"])["key"]
    area._changes[key] = {"earlier_area_m2": 300.0, "latest_area_m2": 650.0004, "added_area_m2": 360.0006,
                          "removed_area_m2": 10.0, "net_change_m2": 350.0, "compared_area_m2": 900.0}
    answer = invoicing.create(request(result, basis="new"))
    assert answer["lines"][0]["qty"] == "360.001"
    row = json.loads(files(invoicing, answer)["measurement.json"])["measurements"][0]
    assert row["qty_period"] == 360.001
    other = measure(area, [down(100), down(800)], (500, 335))                   # another selection
    assert area.measurement(other["measurement_id"])["change"] is None


@pytest.mark.parametrize("changes, message", [
    ({"confirmed": False}, "confirm"), ({"items": []}, "at least one"), ({"items": ["01.0010"]}, "m²"),
    ({"measurement_id": "area-gone"}, "Measure area again"), ({"basis": "all"}, "basis"),
])
def test_incomplete_requests_are_refused(changes, message):
    _, result, invoicing = measured()
    with pytest.raises(ValueError, match=message):
        invoicing.create(request(result, **changes))


def test_over_http():
    area, result, invoicing = measured()

    class Tiles:
        max_level = 0
        overview = staticmethod(lambda: b"")

    area.latest.path = type("P", (), {"name": "latest.tif"})
    area.latest.info = {"crs": "EPSG:25832", "transform": list(area.latest.transform)[:6], "resolution": [0.025, 0.025]}
    server = make_server(area.latest, Tiles(), area.analyzer, 0, area_calculation=area, invoicing=invoicing)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def call(method, path, body=None):
        connection = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=10)
        connection.request(method, path, None if body is None else json.dumps(body))
        response = connection.getresponse()
        found = response.status, dict(response.getheaders()), response.read()
        connection.close()
        return found

    try:
        status, _, body = call("GET", "/api/invoice/contract")
        assert status == 200 and "02.0040" in [i["oz"] for i in json.loads(body)["items"]]
        status, _, body = call("POST", "/api/invoice", request(result))
        assert status == 201
        links = json.loads(body)["files"]
        status, headers, body = call("GET", links["invoice.html"])
        assert status == 200 and headers["Content-Security-Policy"].startswith("default-src 'none'")
        status, headers, _ = call("GET", links["invoice.x89"])
        assert status == 200 and "attachment" in headers["Content-Disposition"]
        status, _, body = call("POST", "/api/invoice", request(result, number="<x>"))
        assert status == 422 and "invoice number" in json.loads(body)["error"]
        assert call("POST", "/api/invoice", request(result, confirmed=False))[0] == 400
        assert call("GET", "/api/invoice/inv-000000000000/invoice.html")[0] == 404
    finally:
        server.shutdown()
        server.server_close()
