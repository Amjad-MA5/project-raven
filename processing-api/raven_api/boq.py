"""The contract bill of quantities (Leistungsverzeichnis) from a GAEB DA XML 3.x file (X83, X84 or X86).

Billing needs the item numbers, texts, units, quantities and unit prices as agreed, plus both parties. Element
names are matched by local name, so every 3.x namespace works. A port of Raven's ``readBoQ.ts``.
"""
from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

MAX_BYTES = 20 << 20
UNIT_ALIASES = {
    "m3": "m3", "m³": "m3", "cbm": "m3", "kbm": "m3",
    "m2": "m2", "m²": "m2", "qm": "m2",
    "m": "m", "lfm": "m", "lfdm": "m", "lm": "m",
    "stk": "Stk", "st": "Stk", "stck": "Stk", "stück": "Stk", "stueck": "Stk", "pcs": "Stk",
    "t": "t", "to": "t",
    "psch": "psch", "pausch": "psch",
    "h": "h", "std": "h",
}


class BoQError(ValueError):
    pass


def normalize_unit(unit: str) -> str:
    """Contract units are written many ways; this maps the common spellings to one form."""
    key = re.sub(r"\.$", "", unit.strip().lower())
    return UNIT_ALIASES.get(key, unit.strip())


@dataclass(frozen=True)
class Party:
    name: str = ""
    street: str = ""
    postcode: str = ""
    city: str = ""


@dataclass(frozen=True)
class Item:
    oz: str                       # category numbers and item number joined by dots: "02.0040"
    rno_part: str
    rno_index: str
    short_text: str
    long_text: tuple[str, ...]
    unit: str                     # as the contract writes it
    qty: float
    unit_price: float             # net


@dataclass(frozen=True)
class Category:
    rno_part: str
    label: str
    categories: tuple["Category", ...]
    items: tuple[Item, ...]


@dataclass(frozen=True)
class BoQ:
    project_name: str
    project_number: str
    boq_id: str
    boq_name: str
    boq_label: str
    currency: str
    vat_percent: float
    owner: Party
    contractor: Party
    breakdown: tuple[tuple[str, int], ...]
    categories: tuple[Category, ...]
    source: str

    def items(self) -> list[Item]:
        """Every item, in bill order."""
        out: list[Item] = []

        def walk(category: Category):
            for sub in category.categories:
                walk(sub)
            out.extend(category.items)

        for category in self.categories:
            walk(category)
        return out


def _local(element) -> str:
    return element.tag.rsplit("}", 1)[-1]


def _kids(parent, name: str) -> list:
    return [] if parent is None else [c for c in parent if _local(c) == name]


def _kid(parent, *names: str):
    for name in names:
        found = _kids(parent, name)
        parent = found[0] if found else None
    return parent


def _text(element) -> str:
    return "" if element is None else " ".join("".join(element.itertext()).split())


def _number(element, where: str) -> float:
    text = _text(element)
    if not text:
        return 0.0
    try:
        value = float(text)
    except ValueError:
        value = math.nan
    if not math.isfinite(value):
        raise BoQError(f"{where}: {text!r} is not a number")
    return value


def _party(parent) -> Party:
    address = _kid(parent, "Address")
    name = " ".join(filter(None, (_text(_kid(address, "Name1")), _text(_kid(address, "Name2")))))
    return Party(name, *(_text(_kid(address, tag)) for tag in ("Street", "PCode", "City")))


def _paragraphs(element) -> tuple[str, ...]:
    if element is None:
        return ()
    paragraphs = [_text(p) for p in element.iter() if _local(p) == "p"]
    return tuple(filter(None, paragraphs or [_text(element)]))


def _item(element, numbers: list[str]) -> Item:
    rno_part, rno_index = element.get("RNoPart", ""), element.get("RNoIndex", "")
    oz = ".".join(filter(None, [*numbers, rno_part, rno_index]))
    complete = _kid(element, "Description", "CompleteText")
    long_text = _paragraphs(_kid(complete, "DetailTxt", "Text"))
    outline = _text(_kid(complete, "OutlineText", "OutlTxt", "TextOutlTxt"))
    first = " ".join(long_text)
    short = outline or (f"{first[:69]}…" if len(first) > 70 else first)
    qty = _kid(element, "Qty")
    return Item(oz, rno_part, rno_index, short, long_text, _text(_kid(element, "QU")),
                _number(qty if qty is not None else _kid(element, "PredQty"), f"item {oz}, quantity"),
                _number(_kid(element, "UP"), f"item {oz}, unit price"))


def _body(body, numbers: list[str]) -> tuple[tuple[Category, ...], tuple[Item, ...]]:
    categories = []
    for element in _kids(body, "BoQCtgy"):
        rno_part = element.get("RNoPart", "")
        inner, items = _body(_kid(element, "BoQBody"), [*numbers, rno_part])
        categories.append(Category(rno_part, _text(_kid(element, "LblTx")), inner, items))
    items = tuple(_item(e, numbers) for lst in _kids(body, "Itemlist") for e in _kids(lst, "Item"))
    return tuple(categories), items


def parse_boq(data: bytes, source: str) -> BoQ:
    if len(data) > MAX_BYTES:
        raise BoQError(f"{source}: the contract file is larger than {MAX_BYTES >> 20} MB")
    if b"<!DOCTYPE" in data or b"<!ENTITY" in data:
        raise BoQError(f"{source}: document type declarations are not accepted")
    try:
        root = ET.fromstring(data)
    except ET.ParseError as exc:
        raise BoQError(f"{source} is not XML: {exc}") from None
    if _local(root) != "GAEB":
        raise BoQError(f"{source} is not a GAEB file")
    award = _kid(root, "Award")
    boq = _kid(award, "BoQ")
    if boq is None:
        raise BoQError(f"{source} holds no bill of quantities (use X83, X84 or X86)")
    info = _kid(boq, "BoQInfo")
    categories, items = _body(_kid(boq, "BoQBody"), [])
    if items:   # items directly under the bill go into one unnamed category
        categories += (Category("", "", (), items),)
    if not categories:
        raise BoQError(f"{source} holds no items")
    breakdown = tuple(
        (_text(_kid(b, "Type")), int(_number(_kid(b, "Length"), "numbering")))
        for b in _kids(info if info is not None else boq, "BoQBkdn")
        if _text(_kid(b, "Type")) in ("Lot", "BoQLevel", "Item", "Index"))
    project = _kid(root, "PrjInfo")
    vat_element = _kid(info, "Totals", "VAT")      # an agreed 0 % (reverse charge, §13b UStG) stays 0
    vat = _number(vat_element, "VAT") if _text(vat_element) else 19.0
    if vat < 0:
        raise BoQError(f"{source}: the VAT rate is negative")
    return BoQ(
        project_name=_text(_kid(project, "NamePrj")) or _text(_kid(project, "LblPrj")) or source,
        project_number=_text(_kid(award, "AwardInfo", "ContrNo")) or _text(_kid(project, "LblPrj")),
        boq_id=boq.get("ID") or "B1",
        boq_name=_text(_kid(info, "Name")) or "LV",
        boq_label=_text(_kid(info, "LblBoQ")) or source,
        currency=_text(_kid(award, "AwardInfo", "Cur")) or _text(_kid(project, "Cur")) or "EUR",
        vat_percent=vat,
        owner=_party(_kid(award, "OWN")),
        contractor=_party(_kid(award, "CTR")),
        breakdown=breakdown or (("BoQLevel", 2), ("Item", 4)),
        categories=categories,
        source=source,
    )


def read_boq(path: str | Path) -> BoQ:
    path = Path(path)
    return parse_boq(path.read_bytes(), path.name)
