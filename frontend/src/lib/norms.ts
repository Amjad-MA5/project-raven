/**
 * The German rules a bill of quantities is made by, and where each one applies in Raven.
 *
 * - VOB/B (DIN 1961), the contract terms for billing: unit prices (§2(2)), quantities above 110 %
 *   (§2(3)), additional work (§2(6)), verifiable billing and joint findings (§14), interim
 *   payments (§16).
 * - VOB/C, the ATV: DIN 18299 for all work and one standard per trade. Section 5 "Abrechnung" of
 *   each says how its work is measured.
 * - GAEB DA XML and the REB procedures, for exchanging and calculating bills, takeoffs and invoices.
 *
 * The ATV texts are sold by DIN Media. The rules shown (wording in i18n.ts) are summarised from
 * public commentary; the edition the contract names, its preliminary notes and the ZTV decide.
 */
import type { ItemSummary } from './billing.ts';
import { normalizeUnit } from './numbers.ts';
import type { ContractCategory, ContractItem, Measurement } from './types.ts';

/** The ATV of VOB/C that road works are billed by; 18299 applies to all of them. */
export const ATV_CODES = ['18299', '18300', '18306', '18315', '18316', '18317', '18318'] as const;
export type AtvCode = (typeof ATV_CODES)[number];

export const isAtv = (code: string): code is AtvCode => (ATV_CODES as readonly string[]).includes(code);

/** Words in an item's text that name its trade, checked in this order (asphalt before base layer). */
const TRADE_WORDS: [RegExp, AtvCode][] = [
  [/asphalt|\bAC \d|splittmastix|\bSMA\b/i, '18317'],
  [/pflaster|platten|bord|einfassung|randstein|rinnenstein/i, '18318'],
  [/hydraulisch|betontragschicht|\bHGT\b/i, '18316'],
  [/frostschutz|schottertragschicht|kiestragschicht|ohne bindemittel|ungebunden/i, '18315'],
  [/schacht|ablauf|abläufe|sinkkasten|kanal|rohrleitung|entwässerung/i, '18306'],
  [/oberboden|boden|damm|planum|aushub|abtrag|auftrag|böschung|verfüll|\berd/i, '18300'],
];

function tradeOf(text: string): AtvCode | undefined {
  return TRADE_WORDS.find(([words]) => words.test(text))?.[1];
}

/**
 * The ATV a contract item is billed by, from its short text and, failing that, the sections of the
 * bill it sits in (innermost first). DIN 18299 when neither names a trade.
 */
export function atvForItem(item: ContractItem, categories: ContractCategory[]): AtvCode {
  return tradeOf(item.shortText) ?? [...categories].reverse().map((c) => tradeOf(c.label)).find(Boolean) ?? '18299';
}

/** "DIN 18317", "ATV DIN 18317" or "18317" to "18317"; undefined when no five-digit number is given. */
export function normalizeAtv(value: string): string | undefined {
  return /\b(\d{5})\b/.exec(value)?.[1];
}

/** Counts are billed in whole pieces (Abrechnung nach Anzahl). */
export const isCountUnit = (unit: string) => normalizeUnit(unit) === 'Stk';

/**
 * The ATV an item in the bill falls under: from the contract item, or for measured items outside
 * the contract from what the processing stated for its rows.
 */
export function atvOf(s: Pick<ItemSummary, 'item' | 'categories' | 'rows'>): string {
  const fromContract = s.item ? atvForItem(s.item, s.categories) : '18299';
  if (fromContract !== '18299') return fromContract;
  const declared = s.rows.map((m) => m.atv).find(Boolean);
  return declared ?? fromContract;
}

/** One ATV in the bill: the items it covers, the methods used for them and what the processing stated. */
export interface StandardInBill {
  code: string;
  /** Whether Raven has the wording of its billing rule; otherwise only the number is shown. */
  known: boolean;
  items: ItemSummary[];
  methods: string[];
  /** Rows of these items by the ATV the processing stated: the same, another one, or none. */
  rows: { same: number; other: number; none: number };
}

/** The ATVs of the contract items in the bill, in the order of the standards. */
export function standardsInBill(items: ItemSummary[]): StandardInBill[] {
  const map = new Map<string, StandardInBill>();
  for (const s of items) {
    if (!s.item) continue;
    const code = atvOf(s);
    const entry = map.get(code) ?? { code, known: isAtv(code), items: [], methods: [], rows: { same: 0, other: 0, none: 0 } };
    entry.items.push(s);
    for (const m of s.rows) {
      const method = m.method.trim();
      if (method && !entry.methods.includes(method)) entry.methods.push(method);
      entry.rows[declaredState(m, code)]++;
    }
    map.set(code, entry);
  }
  return [...map.values()].sort((a, b) => a.code.localeCompare(b.code));
}

function declaredState(m: Measurement, code: string): 'same' | 'other' | 'none' {
  if (!m.atv) return 'none';
  return m.atv === code ? 'same' : 'other';
}

/**
 * The layers a takeoff passes through, from the contract bill to the files for the client; each
 * has the rules it follows and what Raven does there (wording in i18n.ts as layer_<id>…).
 */
export const LAYERS = ['contract', 'flights', 'measure', 'match', 'check', 'bill', 'output'] as const;
export type LayerId = (typeof LAYERS)[number];
