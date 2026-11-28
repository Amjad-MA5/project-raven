/** Numbers, money and dates in the reader's language. */
import { displayDecimals, formatStation } from './lib/numbers.ts';

export interface Format {
  qty: (n: number, unit: string) => string;
  num: (n: number, decimals?: number) => string;
  money: (cents: number) => string;
  percent: (share: number) => string;
  date: (iso: string) => string;
  station: (m: number) => string;
}

export function makeFormat(locale: string, currency = 'EUR'): Format {
  const numbers = new Map<number, Intl.NumberFormat>();
  const nf = (d: number) => {
    if (!numbers.has(d)) numbers.set(d, new Intl.NumberFormat(locale, { minimumFractionDigits: d, maximumFractionDigits: d }));
    return numbers.get(d)!;
  };
  let moneyFormat: Intl.NumberFormat;
  try {
    moneyFormat = new Intl.NumberFormat(locale, { style: 'currency', currency });
  } catch {
    moneyFormat = new Intl.NumberFormat(locale, { style: 'currency', currency: 'EUR' });
  }
  return {
    qty: (n, unit) => nf(displayDecimals(unit)).format(n),
    num: (n, decimals = 1) => nf(decimals).format(n),
    money: (cents) => moneyFormat.format(cents / 100),
    percent: (share) => `${nf(0).format(share * 100)} %`,
    date: (iso) => {
      const m = /^(\d{4})-(\d{2})-(\d{2})$/.exec(iso);
      if (!m) return iso || '–';
      return new Date(Date.UTC(+m[1], +m[2] - 1, +m[3])).toLocaleDateString(locale, {
        day: '2-digit', month: '2-digit', year: 'numeric', timeZone: 'UTC',
      });
    },
    station: formatStation,
  };
}
