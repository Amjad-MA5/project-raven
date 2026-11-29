"""Reading the contract bill and pricing a measurement file (the example contract, invented prices)."""
from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from raven_api.boq import BoQError, parse_boq, read_boq
from raven_api.contract import ApiError
from raven_api.invoice import line_cents, make_invoice, to_milli, write_html, write_x89

CONTRACT = Path(__file__).resolve().parents[1] / "examples" / "K158_LV_Beispiel.X86"
NS = {"g": "http://www.gaeb.de/GAEB_DA_XML/DA89/3.3"}


def measurements(*rows):
    return {"flights": {"previous": "2026-01-15", "current": "2026-11-05"},
            "measurements": [{"unit": "m2", "status": "ok", **row} for row in rows]}


def invoice(*rows, boq=None, **options):
    options = {"basis": "cumulative", "number": "3", "date": "2026-11-29", **options}
    return make_invoice(boq or read_boq(CONTRACT), measurements(*rows), **options)


def test_the_contract_gives_item_numbers_prices_and_parties():
    boq = read_boq(CONTRACT)
    item = next(i for i in boq.items() if i.oz == "02.0040")
    assert (item.unit, item.unit_price, boq.vat_percent, boq.currency) == ("m2", 12.4, 19.0, "EUR")
    assert boq.owner.city and boq.contractor.street


@pytest.mark.parametrize("data", [b"not xml", b"<Other/>", b"<GAEB/>",
                                  b'<!DOCTYPE GAEB [<!ENTITY a "b">]><GAEB/>'])
def test_files_that_are_no_contract_are_refused(data):
    with pytest.raises(BoQError):
        parse_boq(data, "x.X86")


def test_money_rounds_half_away_from_zero_once():
    assert to_milli(1.0005) == 1001 and to_milli(-1.0005) == -1001
    assert line_cents(1_000, 5) == 1 and line_cents(-1_000, 5) == -1 and line_cents(999, 5) == 0


def test_totals_and_the_x89_agree():
    result = invoice({"oz": "02.0040", "qty_cumulative": 1234.567},
                     {"oz": "02.0020", "qty_cumulative": 1234.567})
    assert [line.item.oz for line in result.lines] == ["02.0020", "02.0040"]       # contract order
    assert [line.amount_cents for line in result.lines] == [2666665, 1530863]
    assert (result.net_cents, result.vat_cents, result.gross_cents) == (4197528, 797530, 4995058)
    root = ET.fromstring(write_x89(result).encode())
    assert [e.text for e in root.findall(".//g:Item/g:IT", NS)] == ["26666.65", "15308.63"]
    assert root.findtext(".//g:BoQInfo/g:Totals/g:TotalGross", namespaces=NS) == "49950.58"


def test_the_period_basis_bills_the_difference_and_rows_to_check_stay_out():
    result = invoice({"oz": "02.0040", "qty_cumulative": 100, "qty_previous": 40},
                     {"oz": "02.0040", "qty_cumulative": 500, "status": "check"}, basis="period")
    assert (result.lines[0].qty, result.net_cents) == (60_000, 74400)


@pytest.mark.parametrize("rows, options, message", [
    ([{"oz": "99.0001", "qty_cumulative": 1}], {}, "not in the contract"),
    ([{"oz": "01.0010", "qty_cumulative": 1}], {}, "agreed in m3"),
    ([{"oz": "02.0040", "qty_cumulative": -1}], {}, "negative"),
    ([{"oz": "02.0040", "qty_cumulative": 0}], {}, "no quantity"),
    ([{"oz": "02.0040", "qty_cumulative": 1}], {"number": "<b>"}, "invoice number"),
    ([{"oz": "02.0040", "qty_cumulative": 1}], {"date": "29.11.2026"}, "YYYY-MM-DD"),
])
def test_what_cannot_be_billed_refuses_the_invoice(rows, options, message):
    with pytest.raises(ApiError, match=message):
        invoice(*rows, **options)


def test_an_agreed_vat_of_zero_stays_zero_and_a_missing_one_is_19():
    text = CONTRACT.read_text(encoding="utf-8")
    zero = parse_boq(text.replace("<VAT>19.00</VAT>", "<VAT>0.00</VAT>").encode(), "x.X86")
    assert invoice({"oz": "02.0040", "qty_cumulative": 10}, boq=zero).vat_cents == 0
    assert parse_boq(text.replace("<VAT>19.00</VAT>", "").encode(), "x.X86").vat_percent == 19.0


def test_a_period_without_a_previous_quantity_is_not_billed_in_full():
    with pytest.raises(ApiError, match="no previous quantity"):
        invoice({"oz": "02.0040", "qty_cumulative": 100}, basis="period")


def test_the_page_is_a_draft_and_escapes_what_it_shows():
    page = write_html(invoice({"oz": "02.0040", "qty_cumulative": 10}), notices=["<script>x</script>"],
                      evidence=[("Method", "<img>")], rings=[[[0, 0], [10, 0], [10, 5]]])
    assert "DRAFT" in page and "<script>" not in page and "<img>" not in page and "<svg" in page
    assert "147.56 EUR" in page
