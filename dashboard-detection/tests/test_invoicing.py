"""Count objects, then a draft invoice for them, over the dashboard's invoicing and HTTP API (stand-in model)."""
import http.client
import json
import threading
import xml.etree.ElementTree as ET

import pytest
from conftest import BOTH, analyzer_for, wait_done
from raven_api.boq import read_boq
from raven_api.contract import ApiError
from tif_loader import TifSource

from dashboard_detection.coverage import Coverage
from dashboard_detection.invoicing import EXAMPLE_CONTRACT, Invoicing, has_imagery, match_earlier
from dashboard_detection.server import Tiles, make_server

ARROW = "05.0010"          # 95.00 EUR each in the example contract
NS = {"g": "http://www.gaeb.de/GAEB_DA_XML/DA89/3.3"}


@pytest.fixture(scope="module")
def scanned(surveys):
    analyzer = analyzer_for(surveys).start()
    wait_done(analyzer)
    source = TifSource(surveys[0])
    yield analyzer, source
    analyzer.stop()
    source.close()


def invoicing_of(scanned):
    analyzer, source = scanned
    return Invoicing(read_boq(EXAMPLE_CONTRACT), analyzer, source.transform, source.crs, "2026-01-15", "2026-11-05")


def request(count, **changes):
    return {"count_id": count["count_id"], "items": {"Arrows": ARROW},
            "basis": "total", "number": "1", "date": "2026-11-29", "confirmed": True, **changes}


def files(invoicing, answer):
    return {name: invoicing.document(answer["id"], name)[0].decode() for name in answer["files"]}


def test_the_invoice_bills_the_objects_the_server_counted(scanned):
    invoicing = invoicing_of(scanned)
    count = invoicing.count({"model": "red", "score": 0.5})
    assert [o["no"] for o in count["objects"]] == [1, 2] and count["compared"]
    assert [o["new"] for o in count["objects"]] == [False, False]             # both were there in January
    answer = invoicing.create(request(count, quantity=999))                   # a quantity sent along is ignored
    assert answer["lines"] == [{"oz": ARROW, "qty": len(BOTH), "amount": "190.00"}]
    assert (answer["net"], answer["vat"], answer["gross"]) == ("190.00", "36.10", "226.10")
    documents = files(invoicing, answer)
    row = json.loads(documents["measurement.json"])["measurements"][0]
    assert (row["oz"], row["unit"], row["qty_cumulative"]) == (ARROW, "Stk", 2)
    assert "qty_previous" not in row
    assert ET.fromstring(documents["invoice.x89"].encode()).findtext(".//g:Item/g:Qty", namespaces=NS) == "2.000"
    page = documents["invoice.html"]
    assert "EXAMPLE CONTRACT" in page and "Counted objects" in page and '<td class="n">2</td>' in page
    features = json.loads(documents["objects.geojson"])["features"]
    assert [f["properties"]["billed"] for f in features] == [True, True]
    assert invoicing.document(answer["id"], "objects.geojson")[2] == row["evidence_ref"]


def test_removed_objects_are_not_billed_but_stay_in_the_evidence(scanned):
    invoicing = invoicing_of(scanned)
    count = invoicing.count({"model": "red", "score": 0.5})
    answer = invoicing.create(request(count, exclude=[2]))
    assert answer["lines"][0]["qty"] == 1
    features = json.loads(files(invoicing, answer)["objects.geojson"])["features"]
    assert [(f["properties"]["billed"], f["properties"]["remark"]) for f in features] == \
        [(True, ""), (False, "removed by the user")]
    with pytest.raises(ApiError, match="no quantity"):
        invoicing.create(request(count, exclude=[1, 2]))


def test_only_newly_detected_objects_are_billed_on_that_basis(scanned):
    analyzer, source = scanned
    invoicing = invoicing_of(scanned)
    with pytest.raises(ApiError, match="no quantity"):                        # nothing new on these surveys
        invoicing.create(request(invoicing.count({"model": "red", "score": 0.5}), basis="new"))
    snapshot = analyzer.snapshot("red")
    snapshot["earlier"]["boxes"] = snapshot["earlier"]["boxes"][:0]           # as if January showed none
    invoicing.analyzer = type("Fixed", (), {"detectors": analyzer.detectors, "floor": analyzer.floor,
                                            "snapshot": lambda self, model: snapshot})()
    count = invoicing.count({"model": "red", "score": 0.5})
    answer = invoicing.create(request(count, basis="new"))
    assert answer["lines"][0]["qty"] == 2
    row = json.loads(files(invoicing, answer)["measurement.json"])["measurements"][0]
    assert (row["qty_cumulative"], row["qty_previous"], row["qty_period"]) == (2, 0, 2)
    snapshot["earlier"]["state"] = "scanning"
    count = invoicing.count({"model": "red", "score": 0.5})
    assert not count["compared"]
    with pytest.raises(ValueError, match="not compared"):
        invoicing.create(request(count, basis="new"))
    snapshot["latest"]["state"] = "scanning"
    with pytest.raises(ValueError, match="not fully scanned"):                # a partial count is never billed
        invoicing.count({"model": "red", "score": 0.5})


def test_matching_uses_each_earlier_object_once():
    def box(x, cls="Arrows"):
        return {"cls": cls, "left": x, "right": x + 1, "bottom": 0, "top": 1}
    assert match_earlier([box(0), box(0.6)], [box(0.1)]) == [True, False]
    assert match_earlier([box(0)], [box(2.4), box(0, "Gully")]) == [False]
    assert match_earlier([box(0)], [box(1.4)]) == [True]                      # shifted, within 1.5 m


def test_places_without_imagery_are_not_called_new(surveys):
    source = TifSource(surveys[0])
    inside = source.transform @ (10, 10)
    assert has_imagery(surveys[1], [inside, (0.0, 0.0)], source.crs) == [True, False]
    source.close()


@pytest.mark.parametrize("changes, message", [
    ({"confirmed": False}, "confirm"), ({"items": {}}, "at least one"), ({"items": {"Arrows": "02.0040"}}, "per piece"),
    ({"items": {"Gully": ARROW}}, "at least one"), ({"count_id": "cnt-gone"}, "count the objects again"),
    ({"basis": "all"}, "basis"), ({"exclude": [3]}, "numbers"), ({"exclude": [True]}, "numbers"),
])
def test_incomplete_requests_are_refused(scanned, changes, message):
    invoicing = invoicing_of(scanned)
    count = invoicing.count({"model": "red", "score": 0.5})
    with pytest.raises(ValueError, match=message):
        invoicing.create(request(count, **changes))


@pytest.mark.parametrize("payload", [None, {}, {"model": "nope", "score": 0.5}, {"model": "red", "score": 0.1},
                                     {"model": "red", "score": "0.5"}, {"model": ["red"], "score": 0.5}])
def test_bad_count_requests_are_refused(scanned, payload):
    with pytest.raises(ValueError):
        invoicing_of(scanned).count(payload)


def test_over_http(scanned):
    analyzer, source = scanned
    server = make_server(source, Tiles(source, Coverage.from_source(source)), analyzer, 0,
                         invoicing=invoicing_of(scanned))
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def call(method, path, body=None, kind="application/json", host="localhost"):
        connection = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=10)
        connection.request(method, path, None if body is None else json.dumps(body),
                           {"Host": host, "Content-Type": kind})
        response = connection.getresponse()
        found = response.status, dict(response.getheaders()), response.read()
        connection.close()
        return found

    try:
        status, _, body = call("GET", "/api/invoice/contract")
        assert status == 200 and ARROW in [i["oz"] for i in json.loads(body)["items"]]
        status, _, body = call("POST", "/api/count", {"model": "red", "score": 0.5})
        assert status == 200
        count = json.loads(body)
        status, _, body = call("POST", "/api/invoice", request(count))
        assert status == 201
        links = json.loads(body)["files"]
        status, headers, _ = call("GET", links["invoice.html"])
        assert status == 200 and headers["Content-Security-Policy"].startswith("default-src 'none'")
        status, headers, _ = call("GET", links["invoice.x89"])
        assert status == 200 and "attachment" in headers["Content-Disposition"]
        status, _, body = call("POST", "/api/invoice", request(count, number="<x>"))
        assert status == 422 and "invoice number" in json.loads(body)["error"]
        assert call("POST", "/api/invoice", request(count, confirmed=False))[0] == 400
        assert call("POST", "/api/invoice", request(count), kind="text/plain")[0] == 415
        assert call("POST", "/api/invoice", request(count), host="example.com")[0] == 403
        assert call("GET", "/api/invoice/inv-000000000000/invoice.html")[0] == 404
    finally:
        server.shutdown()
        server.server_close()
