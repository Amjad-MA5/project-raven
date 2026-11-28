import { describe, expect, it } from 'vitest';
import { flattenItems } from './gaeb/readBoQ.ts';
import { atvForItem, normalizeAtv } from './norms.ts';
import { exampleContract } from './testData.ts';
import type { ContractItem } from './types.ts';

const item = (shortText: string): ContractItem => ({ oz: '01', rnoPart: '01', shortText, longText: [], unit: 'm2', qty: 1, unitPrice: 1 });

describe('VOB/C standards (ATV) per contract item', () => {
  it('finds the ATV of every item in the example bill', () => {
    const atv = Object.fromEntries(flattenItems(exampleContract()).map(({ item: i, categories }) => [i.oz, atvForItem(i, categories)]));
    expect(atv).toEqual({
      '01.0010': '18300', // Oberboden abtragen
      '01.0020': '18300', // Boden lösen
      '01.0030': '18300', // Dammschüttung
      '01.0040': '18300', // Erdplanum
      '02.0010': '18315', // Frostschutzschicht
      '02.0020': '18317', // Asphalttragschicht: asphalt, not an unbound base layer
      '02.0030': '18317',
      '02.0040': '18317',
      '03.0010': '18306', // Straßenablauf
      '03.0020': '18306', // Schacht
      '04.0010': '18318', // Hochbord
    });
  });

  it('falls back to the section of the bill, then to DIN 18299', () => {
    const earthworks = { rnoPart: '01', label: 'Erdarbeiten', categories: [], items: [] };
    expect(atvForItem(item('Position 7'), [earthworks])).toBe('18300');
    expect(atvForItem(item('Baustelle einrichten'), [])).toBe('18299');
    expect(atvForItem(item('Pflasterdecke aus Betonstein'), [])).toBe('18318');
  });

  it('reads the number from the usual ways of writing it', () => {
    expect(normalizeAtv('ATV DIN 18317')).toBe('18317');
    expect(normalizeAtv('DIN 18300:2019-09')).toBe('18300');
    expect(normalizeAtv('18306')).toBe('18306');
    expect(normalizeAtv('Erdarbeiten')).toBeUndefined();
  });
});
