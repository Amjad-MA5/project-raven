"""Interim invoice (Abschlagsrechnung) from a measurement file and the contract bill.

:func:`make_invoice` prices the measured rows, :func:`write_x89` writes the GAEB X89 invoice and
:func:`write_html` a printable page. Quantities are held in thousandths and money in cents, as integers, with
the rounding of Raven's ``numbers.ts``; the X89 layout is that of Raven's ``exports.ts``.

Every invoice is marked a draft: the quantities are proposals until checked, and the page carries no tax
number or bank details.
"""
from __future__ import annotations

import html
import math
import re
from dataclasses import dataclass
from datetime import date as Date

from .boq import BoQ, Category, Item, Party, normalize_unit
from .contract import ApiError

BASES = ("cumulative", "period")
NUMBER = re.compile(r"^[0-9A-Za-z][0-9A-Za-z ._/-]{0,19}$")
X89_NAMESPACE = "http://www.gaeb.de/GAEB_DA_XML/DA89/3.3"
INVALID_XML = re.compile("[\x00-\x08\x0b\x0c\x0e-\x1f\ud800-\udfff￾￿]")


def _bad(message: str) -> ApiError:
    return ApiError(422, "invoice_refused", message)


# ---- exact arithmetic ----------------------------------------------------------------------------------------
def round_half_away(x: float) -> int:
    return int(math.copysign(math.floor(abs(x) + 1e-9 + 0.5), x))


def to_milli(value: float) -> int:
    return round_half_away(value * 1000)


def line_cents(qty_milli: int, price_milli: int) -> int:
    """Quantity times unit price, rounded once."""
    product = qty_milli * price_milli
    cents = (abs(product) + 5000) // 10000
    return cents if product >= 0 else -cents


def fixed(scaled: int, decimals: int) -> str:
    """An integer count of 10^-decimals units as a plain decimal string: 12500, 3 -> "12.500"."""
    whole, frac = divmod(abs(scaled), 10 ** decimals)
    return f"{'-' if scaled < 0 else ''}{whole}.{frac:0{decimals}d}"


def _unit_price(price: float) -> str:
    milli = to_milli(price)
    return fixed(milli // 10, 2) if milli % 10 == 0 else fixed(milli, 3)


# ---- the invoice ---------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Line:
    item: Item
    previous: int          # thousandths
    cumulative: int
    qty: int               # what this invoice bills: cumulative, or cumulative - previous
    amount_cents: int


@dataclass(frozen=True)
class Invoice:
    boq: BoQ
    number: str
    date: str
    basis: str
    flights: tuple[str, str]
    lines: tuple[Line, ...]
    net_cents: int
    vat_cents: int

    @property
    def gross_cents(self) -> int:
        return self.net_cents + self.vat_cents


def make_invoice(boq: BoQ, measurements: dict, *, basis: str, number: str, date: str) -> Invoice:
    """Price the rows of a measurement file (``contract.measurement_set``) that need no check on site.

    A row whose item is not in the contract, whose unit differs, or whose quantities are unusable refuses the
    whole invoice: nothing is dropped silently. Rows with status "check" are left out.
    """
    if basis not in BASES:
        raise _bad(f"basis must be one of {', '.join(BASES)}")
    if not isinstance(number, str) or not NUMBER.match(number):
        raise _bad("the invoice number needs 1 to 20 letters, digits, spaces or . _ / -")
    try:
        if not isinstance(date, str) or Date.fromisoformat(date).isoformat() != date:
            raise ValueError
    except ValueError:
        raise _bad("the invoice date must be YYYY-MM-DD") from None
    for role, party in (("owner", boq.owner), ("contractor", boq.contractor)):
        if not all((party.name, party.street, party.postcode, party.city)):
            raise _bad(f"the contract lacks the {role}'s name, street, postcode or city, which a GAEB invoice needs")
    items = {item.oz: item for item in boq.items()}
    totals: dict[str, list[int]] = {}
    for row in measurements.get("measurements", []):
        item = items.get(row["oz"])
        if item is None:
            raise _bad(f"item {row['oz']} is not in the contract: it needs a change order (Nachtrag)")
        if normalize_unit(item.unit) != normalize_unit(row["unit"]):
            raise _bad(f"item {item.oz} is agreed in {item.unit}, but was measured in {row['unit']}")
        cumulative, previous = to_milli(row["qty_cumulative"]), to_milli(row.get("qty_previous", 0))
        if cumulative < 0 or previous < 0:
            raise _bad(f"item {item.oz} has a negative quantity")
        if row.get("status", "ok") != "ok":
            continue
        if basis == "period" and "qty_previous" not in row:
            raise _bad(f"item {item.oz} has no previous quantity: this period cannot be billed")
        total = totals.setdefault(item.oz, [0, 0])
        total[0] += previous
        total[1] += cumulative
    lines = []
    for item in boq.items():
        if item.oz not in totals:
            continue
        previous, cumulative = totals[item.oz]
        qty = cumulative if basis == "cumulative" else cumulative - previous
        if qty:
            if item.unit_price <= 0:
                raise _bad(f"item {item.oz} has no unit price in the contract")
            lines.append(Line(item, previous, cumulative, qty, line_cents(qty, to_milli(item.unit_price))))
    if not lines:
        raise _bad("there is no quantity to bill")
    net = sum(line.amount_cents for line in lines)
    flights = measurements.get("flights", {})
    return Invoice(boq, number, date, basis, (flights.get("previous", ""), flights.get("current", "")),
                   tuple(lines), net, round_half_away(net * boq.vat_percent / 100))


# ---- GAEB X89 ------------------------------------------------------------------------------------------------
def _escape(text: str, attribute: bool = False) -> str:
    text = INVALID_XML.sub("", text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return text.replace('"', "&quot;") if attribute else text


def _el(name: str, *children, **attrs):
    """An element as ``(name, attributes, children)``; empty attributes and ``None`` children are left out."""
    return name, {k: v for k, v in attrs.items() if v}, [c for c in children if c is not None]


def _text_el(name: str, text: str):
    return _el(name, text) if text else None


def _render(node, depth: int, out: list[str]):
    name, attrs, children = node
    pad = "  " * depth
    head = name + "".join(f' {k}="{_escape(v, True)}"' for k, v in attrs.items())
    if not children:
        out.append(f"{pad}<{head}/>")
    elif all(isinstance(c, str) for c in children):
        out.append(f"{pad}<{head}>{_escape(''.join(children))}</{name}>")
    else:
        out.append(f"{pad}<{head}>")
        for child in children:
            _render(child, depth + 1, out)
        out.append(f"{pad}</{name}>")


def _xml_id(text: str) -> str:
    text = re.sub(r"[^A-Za-z0-9_.-]", "_", text)
    return text if re.match(r"[A-Za-z_]", text) else f"_{text}"


def _rich(name: str, lines):
    return _el(name, *(_el("p", _el("span", line)) for line in lines))


def _address(party: Party):
    return _el("Address", _el("Name1", party.name[:40]), _text_el("Street", party.street[:40]),
               _text_el("PCode", party.postcode[:20]), _text_el("City", party.city[:40]))


def write_x89(invoice: Invoice) -> str:
    boq = invoice.boq
    billed = {line.item.oz: line for line in invoice.lines}

    def item_element(line: Line):
        item = line.item
        return _el("Item",
                   _el("Qty", fixed(line.qty, 3)), _el("QU", item.unit[:4]),
                   _el("UP", _unit_price(item.unit_price)), _el("IT", fixed(line.amount_cents, 2)),
                   _el("Description", _el(
                       "CompleteText",
                       _el("DetailTxt", _rich("Text", item.long_text or (item.short_text,))),
                       _el("OutlineText", _el("OutlTxt", _rich("TextOutlTxt", [item.short_text[:70]]))))),
                   ID=_xml_id(f"I_{item.oz}"), RNoPart=item.rno_part, RNoIndex=item.rno_index)

    def walk(categories: tuple[Category, ...], path: list[str]) -> tuple[list, int]:
        """The sections holding billed items, and their total in cents."""
        out, total = [], 0
        for category in categories:
            here = [*path, category.rno_part] if category.rno_part else path
            inner, below = walk(category.categories, here)
            lines = [billed[i.oz] for i in category.items if i.oz in billed]
            below += sum(line.amount_cents for line in lines)
            elements = [item_element(line) for line in lines]
            if not inner and not elements:
                continue
            total += below
            if not category.rno_part:
                out += [*inner, *elements]
                continue
            out.append(_el("BoQCtgy",
                           _rich("LblTx", [category.label or ".".join(here)]),
                           _el("BoQBody", *inner, _el("Itemlist", *elements) if elements else None),
                           _el("Totals", _el("Total", fixed(below, 2))),
                           ID=_xml_id(f"C_{'_'.join(here)}"), RNoPart=here[-1]))
        return out, total

    body, _ = walk(boq.categories, [])
    top_items = [e for e in body if e[0] == "Item"]
    root = _el(
        "GAEB",
        _el("GAEBInfo", _el("Version", "3.3"), _el("VersDate", "2021-05"), _el("Date", invoice.date),
            _el("ProgSystem", "Project Raven 0.1"), _el("ProgName", "Raven")),
        _el("PrjInfo", _text_el("NamePrj", boq.project_name[:60]), _text_el("LblPrj", boq.project_number[:100]),
            _text_el("Cur", boq.currency)),
        _el("Award",
            _el("DP", "89"),
            _el("AwardInfo", _text_el("Cur", boq.currency)),
            _el("OWN", _address(boq.owner)),
            _el("CTR", _address(boq.contractor)),
            _el("BoQ",
                _el("BoQInfo",
                    _text_el("Name", boq.boq_name[:20]),
                    _text_el("LblBoQ", f"ENTWURF Abschlagsrechnung {invoice.number} – {boq.boq_label}"[:60]),
                    _el("OutlCompl", "AllTxt"),
                    *(_el("BoQBkdn", _text_el("Type", kind), _el("Length", str(length)), _el("Num", "Yes"))
                      for kind, length in boq.breakdown),
                    _el("Totals", _el("Total", fixed(invoice.net_cents, 2)),
                        _el("VAT", fixed(round_half_away(boq.vat_percent * 100), 2)),
                        _el("TotalGross", fixed(invoice.gross_cents, 2)))),
                _el("BoQBody", *(e for e in body if e[0] != "Item"),
                    _el("Itemlist", *top_items) if top_items else None),
                ID=_xml_id(boq.boq_id))),
        xmlns=X89_NAMESPACE)
    out = ['<?xml version="1.0" encoding="UTF-8"?>']
    _render(root, 0, out)
    return "\n".join(out) + "\n"


# ---- printable page ------------------------------------------------------------------------------------------
STYLE = """
@page { size: A4 landscape; margin: 14mm; }
body { font: 13px/1.45 system-ui, sans-serif; color: #111; background: #fff; max-width: 1000px; margin: 24px auto; padding: 0 16px; }
h1 { font-size: 21px; margin: 12px 0 4px; } h2 { font-size: 14px; margin: 22px 0 6px; }
.warning { border: 2px solid #a33; color: #7a1f1f; padding: 8px 12px; }
.parties { display: flex; gap: 48px; flex-wrap: wrap; margin: 14px 0; }
table { border-collapse: collapse; width: 100%; } th, td { border-bottom: 1px solid #ccc; padding: 5px 8px; text-align: left; vertical-align: top; }
.n { text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }
tfoot td { border: 0; } tfoot tr:last-child td { font-weight: 700; border-top: 2px solid #111; }
svg { border: 1px solid #ccc; max-width: 100%; height: auto; break-inside: avoid; }
"""


def _sketch(rings: list, points: list) -> str:
    """The measured outline or the counted positions, north up, from map coordinates in metres."""
    corners = [p for ring in rings for p in ring] + [(x, y) for _, x, y, _ in points]
    if not corners:
        return ""
    xs, ys = [p[0] for p in corners], [p[1] for p in corners]
    x0, y1, width, height = min(xs), max(ys), max(xs) - min(xs) or 1, max(ys) - min(ys) or 1
    scale = min(640 / width, (900 if points else 320) / height)     # counted positions need room to be told apart

    def at(x, y):
        return (x - x0) * scale + 12, (y1 - y) * scale + 12

    shapes = []
    if rings:
        path = " ".join("M" + " L".join("{:.1f} {:.1f}".format(*at(x, y)) for x, y in ring) + " Z" for ring in rings)
        shapes.append(f'<path d="{path}" fill="#dcecf5" fill-rule="evenodd" stroke="#135" stroke-width="1.5"/>')
    labelled: list = []
    for label, x, y, billed in points:
        px, py = at(x, y)
        shapes.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4" fill="{"#135" if billed else "#fff"}" stroke="#135"/>')
        if all(abs(px - qx) > 20 or abs(py - qy) > 10 for qx, qy in labelled):    # no numbers on top of each other
            labelled.append((px, py))
            shapes.append(f'<text x="{px + 5:.1f}" y="{py - 4:.1f}" font-size="10">{html.escape(str(label))}</text>')
    w, h = width * scale + 36, height * scale + 24
    kind = "Outline of the measured area" if rings else "Positions of the counted objects"
    return (f'<svg width="{w:.0f}" height="{h:.0f}" viewBox="0 0 {w:.1f} {h:.1f}" role="img" '
            f'aria-label="{kind}">{"".join(shapes)}</svg>'
            f"<div>North up · extent {width:.1f} m × {height:.1f} m"
            f"{' · filled: billed, open: not billed' if points else ''}</div>")


def write_html(invoice: Invoice, *, notices=(), evidence=(), rings=(), points=(), table=None) -> str:
    """``notices`` are extra warnings, ``evidence`` ``(label, value)`` pairs, ``rings`` an outline in metres,
    ``points`` counted positions ``(label, x, y, billed)`` and ``table`` a list ``(title, headers, rows)``."""
    e = html.escape
    boq = invoice.boq

    def money(cents: int) -> str:
        return f"{cents / 100:,.2f} {boq.currency}"

    def quantity(milli: int, unit: str) -> str:
        # whole pieces without decimals: "3.000 Stk" reads as three thousand to a German reader
        whole = normalize_unit(unit) == "Stk" and milli % 1000 == 0
        return f"{milli / 1000:,.{0 if whole else 3}f}"

    def party(title: str, p: Party) -> str:
        return (f"<div><strong>{title}</strong><br>{e(p.name)}<br>{e(p.street)}<br>"
                f"{e(f'{p.postcode} {p.city}'.strip())}</div>")

    rows = "".join(
        f"<tr><td>{e(line.item.oz)}</td><td>{e(line.item.short_text)}</td><td>{e(line.item.unit)}</td>"
        f'<td class="n">{quantity(line.previous, line.item.unit)}</td>'
        f'<td class="n">{quantity(line.cumulative, line.item.unit)}</td>'
        f'<td class="n">{quantity(line.qty, line.item.unit)}</td><td class="n">{_unit_price(line.item.unit_price)}</td>'
        f'<td class="n">{money(line.amount_cents)}</td></tr>' for line in invoice.lines)
    billed = "total to date" if invoice.basis == "cumulative" else "this period (total to date less previous)"
    warnings = ["Draft: check the quantities on site before sending. This page has no tax number, bank details "
                "or deduction of earlier payments.", *notices]
    total = lambda label, cents: f'<tr><td colspan="7" class="n">{label}</td><td class="n">{money(cents)}</td></tr>'
    facts = "".join(f"<tr><th>{e(label)}</th><td>{e(str(value))}</td></tr>" for label, value in evidence)
    figure = _sketch(list(rings), list(points))
    if figure:
        figure = f"<h2>{'Outline' if rings else 'Positions'}</h2>{figure}"
    if table:
        title, headers, entries = table
        head = "".join(f"<th>{e(h)}</th>" for h in headers)
        body = "".join("<tr>" + "".join(f"<td>{e(str(v))}</td>" for v in entry) + "</tr>" for entry in entries)
        figure += f"<h2>{e(title)}</h2><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Draft invoice {e(invoice.number)}</title><style>{STYLE}</style></head><body>
<div class="warning">{"<br>".join(map(e, warnings))}</div>
<h1>Interim invoice (Abschlagsrechnung) {e(invoice.number)} — DRAFT</h1>
<div>Date {e(invoice.date)} · Project {e(boq.project_name)} ({e(boq.project_number)}) · Contract {e(boq.boq_label)}</div>
<div>Surveys {e(invoice.flights[0] or "unknown")} and {e(invoice.flights[1] or "unknown")} · Billed quantity: {billed}</div>
<div class="parties">{party("From (contractor)", boq.contractor)}{party("To (client)", boq.owner)}</div>
<table><thead><tr><th>Item (OZ)</th><th>Description</th><th>Unit</th><th class="n">Previous</th>
<th class="n">To date</th><th class="n">Billed</th><th class="n">Unit price</th><th class="n">Amount</th></tr></thead>
<tbody>{rows}</tbody><tfoot>{total("Net", invoice.net_cents)}
{total(f"VAT {boq.vat_percent:g} %", invoice.vat_cents)}{total("Total due", invoice.gross_cents)}</tfoot></table>
<h2>Measurement</h2><table>{facts}</table>
{figure}
</body></html>
"""
