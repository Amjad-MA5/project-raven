import { describe, expect, it } from 'vitest';
import { fixedFromScaled, formatStation, lineTotalCents, normalizeUnit, sameUnit, unitPriceXml } from './numbers.ts';

describe('billing arithmetic', () => {
  it('prices a line once, rounding half away from zero', () => {
    expect(lineTotalCents(12.5, 42.5)).toBe(53125);
    expect(lineTotalCents(0.005, 1)).toBe(1); // 0.5 cent rounds up
    expect(lineTotalCents(-0.005, 1)).toBe(-1);
    expect(lineTotalCents(1.0005, 1000)).toBe(100100); // quantity to three decimals first
  });

  it('avoids floating-point drift', () => {
    expect(lineTotalCents(0.1 + 0.2, 10)).toBe(300);
  });

  it('writes plain decimals', () => {
    expect(fixedFromScaled(12500, 3)).toBe('12.500');
    expect(fixedFromScaled(-85400, 3)).toBe('-85.400');
    expect(fixedFromScaled(5, 2)).toBe('0.05');
  });

  it('keeps a third decimal in unit prices only when there is one', () => {
    expect(unitPriceXml(4.9)).toBe('4.90');
    expect(unitPriceXml(0.855)).toBe('0.855');
  });
});

describe('units and stations', () => {
  it('treats common spellings as one unit', () => {
    expect(normalizeUnit('m³')).toBe('m3');
    expect(sameUnit('St', 'Stk')).toBe(true);
    expect(sameUnit('lfm', 'm')).toBe(true);
    expect(sameUnit('m2', 'm3')).toBe(false);
  });

  it('formats stations as km+m', () => {
    expect(formatStation(0)).toBe('0+000');
    expect(formatStation(1350.4)).toBe('1+350');
    expect(formatStation(999.6)).toBe('1+000');
  });
});
