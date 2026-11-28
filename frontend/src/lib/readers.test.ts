import { describe, expect, it } from 'vitest';
import { BoQReadError, flattenItems, readBoQ } from './gaeb/readBoQ.ts';
import { MeasurementReadError, parseMeasurementCsv, parseMeasurementFile } from './measurements.ts';
import { domParser, exampleContract, exampleMeasurements, readExample } from './testData.ts';

describe('contract bill (GAEB X86)', () => {
  it('reads items, prices, texts and parties', () => {
    const boq = exampleContract();
    const items = flattenItems(boq);
    expect(items).toHaveLength(11);
    const fill = items.find(({ item }) => item.oz === '01.0030')!;
    expect(fill.item).toMatchObject({ rnoPart: '0030', unit: 'm3', qty: 96000, unitPrice: 16.8, shortText: 'Dammschüttung herstellen' });
    expect(fill.item.longText[0]).toContain('lagenweise einbauen');
    expect(fill.categories.map((c) => c.label)).toEqual(['Erdarbeiten']);
    expect(boq).toMatchObject({ boqId: 'LV_K158', boqName: 'LV K158', currency: 'EUR', vatPercent: 19, projectNumber: '24-0698' });
    expect(boq.owner).toMatchObject({ name: 'Auftraggeber (Beispiel)', postcode: '12345' });
    expect(boq.breakdown).toEqual([{ type: 'BoQLevel', length: 2 }, { type: 'Item', length: 4 }]);
  });

  it('refuses files that are not GAEB bills', () => {
    expect(() => readBoQ('<html/>', 'x.xml', domParser())).toThrow(BoQReadError);
    expect(() => readBoQ('not xml', 'x.xml', domParser())).toThrow(BoQReadError);
  });
});

describe('measurements', () => {
  it('reads the JSON and the CSV form of the same rows alike', () => {
    const json = exampleMeasurements();
    const csv = parseMeasurementFile(readExample('K158_Aufmass_Beispiel.csv'), 'K158_Aufmass_Beispiel.csv');
    expect(json.measurements).toHaveLength(csv.measurements.length);
    expect(csv.measurements).toEqual(json.measurements);
    expect(csv.flights).toEqual(json.flights);
    expect(json.quality).toEqual({ alignmentOffsetM: 0.012, alignmentNoiseM: 0.018, coveragePct: 97.6 });
  });

  it('reads semicolon CSV with decimal commas, as German Excel saves it', () => {
    const set = parseMeasurementCsv(
      'oz;unit;station_from;station_to;qty_cumulative;qty_previous;side;status\n01.0030;m3;0;200;"1.234,5";1000,25;li;prüfen\n',
      'a.csv',
    );
    expect(set.measurements[0]).toMatchObject({ qtyCumulative: 1234.5, qtyPrevious: 1000.25, side: 'L', status: 'check' });
  });

  it('reads the ATV the processing measured by, in any common spelling', () => {
    const set = parseMeasurementCsv(
      'oz,unit,station_from,station_to,qty_cumulative,atv\n02.0020,m2,0,200,10,ATV DIN 18317\n02.0020,m2,200,400,10,18317\n02.0020,m2,400,600,10,\n',
      'a.csv',
    );
    expect(set.measurements.map((m) => m.atv)).toEqual(['18317', '18317', undefined]);
    expect(exampleMeasurements().measurements.every((m) => m.atv)).toBe(true);
  });

  it('works out the previous quantity from the period when only that is given', () => {
    const set = parseMeasurementCsv('oz,unit,station_from,station_to,qty_cumulative,qty_period\n01.0030,m3,0,200,500,120\n', 'a.csv');
    expect(set.measurements[0].qtyPrevious).toBe(380);
  });

  it('refuses a file with missing columns or unreadable rows, naming them', () => {
    expect(() => parseMeasurementCsv('oz,unit\n01,m3\n', 'a.csv')).toThrow(MeasurementReadError);
    try {
      parseMeasurementCsv('oz,unit,station_from,station_to,qty_cumulative\n01.0030,m3,0,200,abc\n,m3,0,200,5\n', 'a.csv');
      expect.unreachable();
    } catch (e) {
      expect((e as MeasurementReadError).rows).toEqual(['1: qty_cumulative', '2: oz']);
    }
  });
});
