/**
 * Reads the contract bill of quantities from a GAEB DA XML 3.x file (X83, X84 or X86): the item
 * numbers, short texts, units, contract quantities and unit prices that billing refers to.
 * Element names are matched by local name, so every 3.x namespace works.
 */
import type { BreakdownLevel, ContractBoQ, ContractCategory, ContractItem, Party } from '../types.ts';

export class BoQReadError extends Error {}

const kids = (parent: Element, name: string): Element[] =>
  Array.from(parent.children).filter((c) => c.localName === name);

const kid = (parent: Element | null | undefined, name: string): Element | null =>
  parent ? (kids(parent, name)[0] ?? null) : null;

const path = (parent: Element | null | undefined, ...names: string[]): Element | null => {
  let current: Element | null | undefined = parent;
  for (const name of names) current = kid(current, name);
  return current ?? null;
};

const text = (element: Element | null | undefined): string =>
  (element?.textContent ?? '').replace(/\s+/g, ' ').trim();

const num = (element: Element | null | undefined): number => {
  const t = text(element);
  if (!t) return 0;
  const value = Number(t);
  return Number.isFinite(value) ? value : 0;
};

function readParty(parent: Element | null): Party | undefined {
  const address = kid(parent, 'Address');
  if (!address) return undefined;
  const name = [text(kid(address, 'Name1')), text(kid(address, 'Name2'))].filter(Boolean).join(' ');
  if (!name) return undefined;
  return {
    name,
    street: text(kid(address, 'Street')) || undefined,
    postcode: text(kid(address, 'PCode')) || undefined,
    city: text(kid(address, 'City')) || undefined,
  };
}

/** Text of a GAEB rich-text element, one string per paragraph. */
function paragraphs(element: Element | null): string[] {
  if (!element) return [];
  const ps = Array.from(element.getElementsByTagNameNS('*', 'p'));
  const lines = ps.length ? ps.map((p) => text(p)) : [text(element)];
  return lines.filter(Boolean);
}

/** Short text (the outline text, or the start of the long text) and the long text paragraphs. */
function itemTexts(item: Element): { shortText: string; longText: string[] } {
  const complete = path(item, 'Description', 'CompleteText');
  const longText = paragraphs(path(complete, 'DetailTxt', 'Text'));
  const outline = text(path(complete, 'OutlineText', 'OutlTxt', 'TextOutlTxt'));
  const first = longText.join(' ');
  const shortText = outline || (first.length > 70 ? `${first.slice(0, 69)}…` : first);
  return { shortText, longText };
}

function readBody(body: Element | null, numbers: string[], warnings: string[]): Pick<ContractCategory, 'categories' | 'items'> {
  const result: Pick<ContractCategory, 'categories' | 'items'> = { categories: [], items: [] };
  if (!body) return result;
  for (const ctgy of kids(body, 'BoQCtgy')) {
    const rnoPart = ctgy.getAttribute('RNoPart') ?? '';
    const inner = readBody(kid(ctgy, 'BoQBody'), [...numbers, rnoPart], warnings);
    result.categories.push({ rnoPart, label: text(kid(ctgy, 'LblTx')), ...inner });
  }
  for (const list of kids(body, 'Itemlist')) {
    for (const item of kids(list, 'Item')) {
      const rnoPart = item.getAttribute('RNoPart') ?? '';
      const rnoIndex = item.getAttribute('RNoIndex') ?? undefined;
      const oz = [...numbers, rnoPart, ...(rnoIndex ? [rnoIndex] : [])].filter(Boolean).join('.');
      const parsed: ContractItem = {
        oz,
        rnoPart,
        rnoIndex,
        ...itemTexts(item),
        unit: text(kid(item, 'QU')),
        qty: num(kid(item, 'Qty') ?? kid(item, 'PredQty')),
        unitPrice: num(kid(item, 'UP')),
      };
      if (!parsed.unit) warnings.push(oz);
      result.items.push(parsed);
    }
  }
  return result;
}

export interface ReadResult {
  boq: ContractBoQ;
  /** Item numbers without a unit (lump sums or text-only items); they cannot take measured quantities. */
  itemsWithoutUnit: string[];
}

export function readBoQ(xml: string, fileName: string, parser: DOMParser = new DOMParser()): ReadResult {
  const doc = parser.parseFromString(xml, 'application/xml');
  if (doc.getElementsByTagName('parsererror').length > 0) {
    throw new BoQReadError('not_xml');
  }
  const root = doc.documentElement;
  if (root.localName !== 'GAEB') throw new BoQReadError('not_gaeb');
  const award = kid(root, 'Award');
  const boqEl = kid(award, 'BoQ');
  if (!award || !boqEl) throw new BoQReadError('no_boq');

  const info = kid(boqEl, 'BoQInfo');
  const breakdown: BreakdownLevel[] = kids(info ?? boqEl, 'BoQBkdn')
    .map((b) => ({ type: text(kid(b, 'Type')) as BreakdownLevel['type'], length: num(kid(b, 'Length')) }))
    .filter((b) => ['Lot', 'BoQLevel', 'Item', 'Index'].includes(b.type));

  const warnings: string[] = [];
  const body = readBody(kid(boqEl, 'BoQBody'), [], warnings);
  if (body.categories.length === 0 && body.items.length === 0) throw new BoQReadError('no_items');

  const prjInfo = kid(root, 'PrjInfo');
  const vat = num(path(info, 'Totals', 'VAT'));
  return {
    boq: {
      projectName: text(kid(prjInfo, 'NamePrj')) || text(kid(prjInfo, 'LblPrj')) || fileName,
      projectNumber: text(path(award, 'AwardInfo', 'ContrNo')) || text(kid(prjInfo, 'LblPrj')),
      boqId: boqEl.getAttribute('ID') ?? 'B1',
      boqName: text(kid(info, 'Name')) || 'LV',
      boqLabel: text(kid(info, 'LblBoQ')) || fileName,
      currency: text(path(award, 'AwardInfo', 'Cur')) || text(kid(prjInfo, 'Cur')) || 'EUR',
      vatPercent: vat > 0 ? vat : 19,
      owner: readParty(kid(award, 'OWN')),
      contractor: readParty(kid(award, 'CTR')),
      breakdown: breakdown.length ? breakdown : [{ type: 'BoQLevel', length: 2 }, { type: 'Item', length: 4 }],
      // Items directly under the bill (no sections) go into one unnamed category.
      categories: [
        ...body.categories,
        ...(body.items.length ? [{ rnoPart: '', label: '', categories: [], items: body.items }] : []),
      ],
      source: fileName,
    },
    itemsWithoutUnit: warnings,
  };
}

/** Every item with the categories above it, in bill order. */
export function flattenItems(boq: ContractBoQ): { item: ContractItem; categories: ContractCategory[] }[] {
  const out: { item: ContractItem; categories: ContractCategory[] }[] = [];
  const walk = (category: ContractCategory, trail: ContractCategory[]) => {
    const here = [...trail, category];
    for (const sub of category.categories) walk(sub, here);
    for (const item of category.items) out.push({ item, categories: here });
  };
  for (const category of boq.categories) walk(category, []);
  return out;
}
