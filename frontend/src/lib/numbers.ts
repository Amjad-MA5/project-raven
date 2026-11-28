/**
 * Exact arithmetic for billing. Quantities are held in thousandths (GAEB quantities have three
 * decimals) and money in cents, as integers, so totals never pick up floating-point drift.
 */

/** Round half away from zero, the commercial rounding used on invoices. */
export function roundHalfAway(x: number): number {
  return Math.sign(x) * Math.round(Math.abs(x) + 1e-9);
}

/** Quantity to thousandths. */
export function toMilli(qty: number): number {
  return roundHalfAway(qty * 1000);
}

/** Money to cents. */
export function toCents(amount: number): number {
  return roundHalfAway(amount * 100);
}

/** Line total in cents: quantity and unit price (GAEB allows three decimals for both), rounded once. */
export function lineTotalCents(qty: number, unitPrice: number): number {
  return roundHalfAway((toMilli(qty) * toMilli(unitPrice)) / 10000);
}

/** An integer count of 10^-decimals units as a plain decimal string: 12500, 3 → "12.500". */
export function fixedFromScaled(scaled: number, decimals: number): string {
  const sign = scaled < 0 ? '-' : '';
  const abs = Math.abs(scaled);
  const factor = 10 ** decimals;
  const whole = Math.floor(abs / factor);
  const frac = String(abs % factor).padStart(decimals, '0');
  return decimals > 0 ? `${sign}${whole}.${frac}` : `${sign}${whole}`;
}

export const qtyXml = (qty: number): string => fixedFromScaled(toMilli(qty), 3);
export const centsXml = (cents: number): string => fixedFromScaled(cents, 2);

/** Unit price with two decimals, or three when the contract states a tenth of a cent. */
export function unitPriceXml(price: number): string {
  const milli = toMilli(price);
  return milli % 10 === 0 ? fixedFromScaled(milli / 10, 2) : fixedFromScaled(milli, 3);
}

/** Contract units are written many ways; this maps the common spellings to one form. */
const UNIT_ALIASES: Record<string, string> = {
  'm3': 'm3', 'm³': 'm3', 'cbm': 'm3', 'kbm': 'm3',
  'm2': 'm2', 'm²': 'm2', 'qm': 'm2',
  'm': 'm', 'lfm': 'm', 'lfdm': 'm', 'lm': 'm',
  'stk': 'Stk', 'st': 'Stk', 'stck': 'Stk', 'stück': 'Stk', 'stueck': 'Stk', 'pcs': 'Stk',
  't': 't', 'to': 't',
  'psch': 'psch', 'pausch': 'psch',
  'h': 'h', 'std': 'h',
};

export function normalizeUnit(unit: string): string {
  const key = unit.trim().toLowerCase().replace(/\.$/, '');
  return UNIT_ALIASES[key] ?? unit.trim();
}

export function sameUnit(a: string, b: string): boolean {
  return normalizeUnit(a) === normalizeUnit(b);
}

/** Road station in the usual km+m form: 1350.4 → "1+350". */
export function formatStation(metres: number): string {
  const m = Math.round(metres);
  const sign = m < 0 ? '-' : '';
  const abs = Math.abs(m);
  return `${sign}${Math.floor(abs / 1000)}+${String(abs % 1000).padStart(3, '0')}`;
}

export function formatStationRange(from: number, to: number): string {
  return `${formatStation(from)}–${formatStation(to)}`;
}

/** Decimals worth showing for a unit: whole pieces, one decimal for lengths, areas and volumes. */
export function displayDecimals(unit: string): number {
  const u = normalizeUnit(unit);
  if (u === 'Stk' || u === 'psch') return 0;
  return 1;
}
