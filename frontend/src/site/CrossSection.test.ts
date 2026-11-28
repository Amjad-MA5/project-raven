import { describe, expect, it } from 'vitest';
import { formatStation, niceTicks, segments } from './CrossSection.tsx';

describe('CrossSection helpers', () => {
  it('formats stations as km+mmm', () => {
    expect(formatStation(1234)).toBe('1+234');
    expect(formatStation(5)).toBe('0+005');
  });
  it('picks nice ticks inside the range', () => {
    expect(niceTicks(0, 10)).toEqual([0, 2, 4, 6, 8, 10]);
    const t = niceTicks(100.2, 101.9);
    expect(t.every((v) => v >= 100.2 && v <= 101.9)).toBe(true);
    expect(t[1] - t[0]).toBeCloseTo(0.5);
  });
  it('splits at NaN', () => {
    expect(segments([1, 2, NaN, NaN, 3])).toEqual([[[0, 1], [1, 2]], [[4, 3]]]);
    expect(segments([NaN])).toEqual([]);
  });
});
