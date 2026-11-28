/**
 * Export of the billed quantities.
 *
 * - X31 Mengenermittlung: the quantity takeoff, one REB 23.003 row per road section, referring to
 *   the contract items by their item number. Layout as written and read by pyGAEB 1.21.
 * - X89 Rechnung: the priced bill for an interim invoice, quantities times contract unit prices.
 *   Same bill structure as X86 (Award/BoQ), which validates against the official X86 schema.
 * - CSV: the same rows for Excel, semicolon separated with decimal commas.
 * - PDF: the takeoff as a document for the client (see ../report.ts and ../pdf/reportPdf.ts).
 *
 * Only rows marked for billing are exported. Versions 3.3 (2021-05) and 3.2 (2013-10) differ
 * only in the namespace and the version header.
 */
import type { BillingSummary, ItemSummary } from '../billing.ts';
import { periodQty } from '../billing.ts';
import { atvOf } from '../norms.ts';
import {
  centsXml, fixedFromScaled, formatStation, lineTotalCents, qtyXml, roundHalfAway, toMilli, unitPriceXml,
} from '../numbers.ts';
import type { ContractBoQ, ContractCategory, Measurement, MeasurementSet, Party } from '../types.ts';
import { el, serialize, textEl, type XmlElement } from './xml.ts';

export type GaebVersion = '3.3' | '3.2';
export type QuantityBasis = 'cumulative' | 'period';
export type ExportFormat = 'X31' | 'X89' | 'CSV' | 'PDF';

export interface ExportOptions {
  format: ExportFormat;
  version: GaebVersion;
  basis: QuantityBasis;
  /** Number of the takeoff or invoice, e.g. "3" for the third interim invoice. */
  number: string;
  /** Date of the file, YYYY-MM-DD. */
  date: string;
  /** Owner and contractor as they go into the file; start from the contract's and can be corrected. */
  owner?: Party;
  contractor?: Party;
}

/** GAEB requires name, street, postcode and city in every address. */
export function missingAddressFields(party: Party | undefined): ('name' | 'street' | 'postcode' | 'city')[] {
  return (['name', 'street', 'postcode', 'city'] as const).filter((k) => !party?.[k]?.trim());
}

export const VERSION_DATES: Record<GaebVersion, string> = { '3.3': '2021-05', '3.2': '2013-10' };
const PROG_SYSTEM = 'Project Raven 0.1';
const PROG_NAME = 'Raven';
const REB_ROW_LENGTH = 80;

const ISO_DATE = /^\d{4}-\d{2}-\d{2}$/;
const isoDate = (d: string | undefined) => (d && ISO_DATE.test(d) ? d : undefined);
const clip = (s: string, max: number) => (s.length > max ? s.slice(0, max) : s);
/** xs:ID values must be XML names. */
const xmlId = (s: string) => s.replace(/[^A-Za-z0-9_.-]/g, '_').replace(/^([^A-Za-z_])/, '_$1');

const namespace = (phase: string, version: GaebVersion) => `http://www.gaeb.de/GAEB_DA_XML/DA${phase}/${version}`;

function gaebInfo(opts: ExportOptions): XmlElement {
  return el('GAEBInfo', {},
    textEl('Version', opts.version),
    textEl('VersDate', VERSION_DATES[opts.version]),
    textEl('Date', isoDate(opts.date) ?? new Date().toISOString().slice(0, 10)),
    textEl('ProgSystem', PROG_SYSTEM),
    textEl('ProgName', PROG_NAME),
  );
}

function address(party: Party | undefined): XmlElement {
  return el('Address', {},
    el('Name1', {}, clip(party?.name.trim() ?? '', 40)),
    textEl('Street', party?.street && clip(party.street.trim(), 40)),
    textEl('PCode', party?.postcode && clip(party.postcode.trim(), 20)),
    textEl('City', party?.city && clip(party.city.trim(), 40)),
  );
}

/** Quantity of an item or row on the chosen basis. */
export const itemQty = (s: ItemSummary, basis: QuantityBasis) => (basis === 'cumulative' ? s.cumulative : s.period);
const rowQty = (m: Measurement, basis: QuantityBasis) => (basis === 'cumulative' ? m.qtyCumulative : periodQty(m));

/** Items that go into the file: in the contract, with billed rows and a quantity that is not zero. */
export function exportItems(summary: BillingSummary, basis: QuantityBasis): ItemSummary[] {
  return summary.items.filter((s) => s.item && s.included.length > 0 && toMilli(itemQty(s, basis)) !== 0);
}

/** An item's amount on the chosen basis: its quantity times its unit price, rounded once, as billing software recomputes it. */
export const itemAmountCents = (s: ItemSummary, basis: QuantityBasis): number =>
  s.item ? lineTotalCents(itemQty(s, basis), s.item.unitPrice) : 0;

/** Net and VAT of the bill on the chosen basis; the X89 invoice and the PDF documentation both use these. */
export function invoiceTotals(boq: ContractBoQ, summary: BillingSummary, basis: QuantityBasis): { netCents: number; vatCents: number } {
  const netCents = exportItems(summary, basis).reduce((sum, s) => sum + itemAmountCents(s, basis), 0);
  return { netCents, vatCents: roundHalfAway((netCents * boq.vatPercent) / 100) };
}

/** Walks the contract's sections, keeping only those that contain exported items. */
function categoryTree(
  categories: ContractCategory[],
  exported: Map<string, ItemSummary>,
  renderCategory: (c: ContractCategory, path: string[], inner: XmlElement[], items: XmlElement[]) => XmlElement,
  renderItem: (s: ItemSummary) => XmlElement,
  path: string[] = [],
): XmlElement[] {
  const out: XmlElement[] = [];
  for (const c of categories) {
    const here = c.rnoPart ? [...path, c.rnoPart] : path;
    const inner = categoryTree(c.categories, exported, renderCategory, renderItem, here);
    const items = c.items.filter((i) => exported.has(i.oz)).map((i) => renderItem(exported.get(i.oz)!));
    if (!inner.length && !items.length) continue;
    out.push(...(c.rnoPart ? [renderCategory(c, here, inner, items)] : [...inner, ...items]));
  }
  return out;
}

const SIDE_TEXT: Record<Measurement['side'], string> = { L: ' li', R: ' re', B: '' };

/** One REB 23.003 takeoff row: where the quantity is, its evidence, and the result. At most 80 characters. */
export function takeoffRow(m: Measurement, qty: number, unit: string): string {
  const result = ` = ${fixedFromScaled(toMilli(qty), 3).replace('.', ',')} ${unit}`;
  const where = `Stat. ${formatStation(m.stationFrom)}-${formatStation(m.stationTo)}${SIDE_TEXT[m.side]}`;
  const evidence = m.evidenceRef ? `, Nachw. ${m.evidenceRef}` : '';
  return clip(`${where}${evidence}`, REB_ROW_LENGTH - result.length) + result;
}

export function writeX31(boq: ContractBoQ, set: MeasurementSet, summary: BillingSummary, opts: ExportOptions): string {
  const items = exportItems(summary, opts.basis);
  const exported = new Map(items.map((s) => [s.oz, s]));

  const renderItem = (s: ItemSummary): XmlElement => {
    const rows = s.included.filter((m) => toMilli(rowQty(m, opts.basis)) !== 0);
    return el('Item', { ID: xmlId(`I_${s.oz}`), RNoPart: s.item!.rnoPart, RNoIndex: s.item!.rnoIndex },
      el('QtyDeterm', {},
        textEl('Qty', qtyXml(itemQty(s, opts.basis))),
        ...rows.map((m) => el('QDetermItem', {}, el('QTakeoff', { Row: takeoffRow(m, rowQty(m, opts.basis), s.item!.unit) }))),
      ),
    );
  };
  // As pyGAEB writes X31: sub-sections in a BoQBody, the section's own items in an Itemlist.
  const renderCategory = (_c: ContractCategory, path: string[], inner: XmlElement[], itemEls: XmlElement[]) =>
    el('BoQCtgy', { ID: xmlId(`C_${path.join('_')}`), RNoPart: path[path.length - 1] },
      inner.length ? el('BoQBody', {}, ...inner) : null,
      itemEls.length ? el('Itemlist', {}, ...itemEls) : null,
    );
  const body = categoryTree(boq.categories, exported, renderCategory, renderItem);
  const topItems = body.filter((e) => e.name === 'Item');
  const topCtgys = body.filter((e) => e.name !== 'Item');

  const projectName = set.project.name || boq.projectName;
  const projectNumber = set.project.number || boq.projectNumber;
  const owner = opts.owner ?? boq.owner;
  const contractor = opts.contractor ?? boq.contractor;
  const root = el('GAEB', { xmlns: namespace('31', opts.version) },
    gaebInfo(opts),
    el('QtyDeterm', {},
      el('PrjInfo', {}, textEl('RefPrjName', projectName), textEl('RefPrjID', projectNumber)),
      el('QtyDetermInfo', {},
        textEl('MethodDescription', 'REB23003-2009'),
        textEl('OrdDescr', `Aufmaß ${opts.number}`.trim()),
        textEl('ProjDescr', projectName),
        textEl('ServiceProvisionStartDate', opts.basis === 'period' ? isoDate(set.flights.previous) : undefined),
        textEl('ServiceProvisionEndDate', isoDate(set.flights.current)),
        contractor ? el('Creator', {}, address(contractor)) : null,
      ),
      textEl('DP', '31'),
      owner ? el('OWN', {}, address(owner)) : null,
      contractor ? el('CTR', {}, address(contractor)) : null,
      el('BoQ', { ID: 'B1' },
        textEl('RefBoQName', boq.boqName),
        textEl('RefBoQID', boq.boqId),
        ...boq.breakdown.map((b) => el('BoQBkdn', {}, textEl('Type', b.type), textEl('Length', String(b.length)))),
        el('BoQBody', {}, ...topCtgys, topItems.length ? el('Itemlist', {}, ...topItems) : null),
      ),
    ),
  );
  return serialize(root);
}

/** Paragraphs in GAEB rich text. */
const richText = (name: string, lines: string[]) => el(name, {}, ...lines.map((line) => el('p', {}, el('span', {}, line))));

export function writeX89(boq: ContractBoQ, set: MeasurementSet, summary: BillingSummary, opts: ExportOptions): {
  xml: string;
  netCents: number;
  vatCents: number;
} {
  const items = exportItems(summary, opts.basis);
  const exported = new Map(items.map((s) => [s.oz, s]));
  const amount = (s: ItemSummary) => itemAmountCents(s, opts.basis);
  const sumOf = (list: ItemSummary[]) => list.reduce((sum, s) => sum + amount(s), 0);

  const renderItem = (s: ItemSummary): XmlElement => {
    const item = s.item!;
    const longText = item.longText.length ? item.longText : [item.shortText];
    return el('Item', { ID: xmlId(`I_${s.oz}`), RNoPart: item.rnoPart, RNoIndex: item.rnoIndex },
      textEl('Qty', qtyXml(itemQty(s, opts.basis))),
      textEl('QU', clip(item.unit, 4)),
      textEl('UP', unitPriceXml(item.unitPrice)),
      textEl('IT', centsXml(amount(s))),
      el('Description', {},
        el('CompleteText', {},
          el('DetailTxt', {}, richText('Text', longText)),
          el('OutlineText', {}, el('OutlTxt', {}, richText('TextOutlTxt', [clip(item.shortText, 70)]))),
        ),
      ),
    );
  };
  // Procurement layout: every section holds a BoQBody (sub-sections or an Itemlist) and its total.
  const itemsUnder = (c: ContractCategory): ItemSummary[] => [
    ...c.items.filter((i) => exported.has(i.oz)).map((i) => exported.get(i.oz)!),
    ...c.categories.flatMap(itemsUnder),
  ];
  const renderCategory = (c: ContractCategory, path: string[], inner: XmlElement[], itemEls: XmlElement[]) =>
    el('BoQCtgy', { ID: xmlId(`C_${path.join('_')}`), RNoPart: path[path.length - 1] },
      richText('LblTx', [c.label || path.join('.')]),
      el('BoQBody', {}, ...inner, itemEls.length ? el('Itemlist', {}, ...itemEls) : null),
      el('Totals', {}, textEl('Total', centsXml(sumOf(itemsUnder(c))))),
    );
  const body = categoryTree(boq.categories, exported, renderCategory, renderItem);
  const topItems = body.filter((e) => e.name === 'Item');
  const topCtgys = body.filter((e) => e.name !== 'Item');

  const { netCents, vatCents } = invoiceTotals(boq, summary, opts.basis);
  const root = el('GAEB', { xmlns: namespace('89', opts.version) },
    gaebInfo(opts),
    el('PrjInfo', {},
      textEl('NamePrj', clip(set.project.name || boq.projectName, 60)),
      textEl('LblPrj', clip(set.project.number || boq.projectNumber, 100)),
      textEl('Cur', boq.currency),
    ),
    el('Award', {},
      textEl('DP', '89'),
      el('AwardInfo', {}, textEl('Cur', boq.currency)),
      // Both parties are required in a priced bill.
      el('OWN', {}, address(opts.owner ?? boq.owner)),
      el('CTR', {}, address(opts.contractor ?? boq.contractor)),
      el('BoQ', { ID: xmlId(boq.boqId || 'B1') },
        el('BoQInfo', {},
          textEl('Name', clip(boq.boqName, 20)),
          textEl('LblBoQ', clip(`${boq.boqLabel} – Abschlagsrechnung ${opts.number}`.trim(), 60)),
          textEl('OutlCompl', 'AllTxt'),
          ...boq.breakdown.map((b) => el('BoQBkdn', {}, textEl('Type', b.type), textEl('Length', String(b.length)), textEl('Num', 'Yes'))),
          el('Totals', {},
            textEl('Total', centsXml(netCents)),
            textEl('VAT', fixedFromScaled(roundHalfAway(boq.vatPercent * 100), 2)),
            textEl('TotalGross', centsXml(netCents + vatCents)),
          ),
        ),
        el('BoQBody', {}, ...topCtgys, topItems.length ? el('Itemlist', {}, ...topItems) : null),
      ),
    ),
  );
  return { xml: serialize(root), netCents, vatCents };
}

const csvCell = (v: string) => (/[;"\n\r]/.test(v) ? `"${v.replace(/"/g, '""')}"` : v);
const deNumber = (scaled: number, decimals: number) => fixedFromScaled(scaled, decimals).replace('.', ',');

/** Every row with its billing decision, for Excel: semicolons, decimal commas, UTF-8 with BOM. */
export function writeCsv(summary: BillingSummary): string {
  const header = [
    'OZ', 'Kurztext', 'Einheit', 'Station von', 'Station bis', 'Seite', 'Vormenge', 'Gesamtmenge',
    'Menge Zeitraum', 'Messunsicherheit ±', 'Messverfahren', 'ATV', 'Nachweis', 'Status Auswertung', 'In Abrechnung', 'EP', 'GP Zeitraum',
  ];
  const lines = [header.join(';')];
  const all = [...summary.items, ...summary.unmatched];
  for (const s of all) {
    for (const m of s.rows) {
      const billed = summary.included.has(m.id);
      const price = s.item?.unitPrice;
      const periodCents = billed && price !== undefined ? lineTotalCents(periodQty(m), price) : 0;
      lines.push([
        m.oz, s.item?.shortText ?? '', m.unit, formatStation(m.stationFrom), formatStation(m.stationTo), m.side,
        deNumber(toMilli(m.qtyPrevious), 3), deNumber(toMilli(m.qtyCumulative), 3), deNumber(toMilli(periodQty(m)), 3),
        deNumber(toMilli(m.uncertainty), 3), m.method, s.item || m.atv ? `DIN ${atvOf(s)}` : '', m.evidenceRef ?? '', m.status, billed ? 'ja' : 'nein',
        price !== undefined ? deNumber(toMilli(price), 3) : '', deNumber(periodCents, 2),
      ].map((v) => csvCell(String(v))).join(';'));
    }
  }
  return '﻿' + lines.join('\r\n') + '\r\n';
}

export function exportFileName(boq: ContractBoQ, set: MeasurementSet, opts: ExportOptions): string {
  const project = (set.project.number || boq.projectNumber || set.project.name || boq.projectName || 'Projekt')
    .replace(/[^A-Za-z0-9-]+/g, '_');
  const kind = opts.format === 'X89' ? 'Rechnung' : opts.format === 'PDF' ? 'Aufmassdokumentation' : 'Aufmass';
  const number = opts.number ? `_${opts.number.replace(/[^A-Za-z0-9-]+/g, '_')}` : '';
  const ext = opts.format === 'CSV' || opts.format === 'PDF' ? opts.format.toLowerCase() : opts.format;
  return `${project}_${kind}${number}_${opts.date}.${ext}`;
}
