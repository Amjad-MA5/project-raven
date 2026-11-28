/** Loads the shipped example files for tests. */
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { JSDOM } from 'jsdom';
import { readBoQ } from './gaeb/readBoQ.ts';
import { parseMeasurementFile } from './measurements.ts';

const exampleDir = fileURLToPath(new URL('../../public/example/', import.meta.url));

export const readExample = (name: string): string => readFileSync(exampleDir + name, 'utf-8');

export function domParser(): DOMParser {
  return new new JSDOM('').window.DOMParser();
}

export function exampleContract() {
  return readBoQ(readExample('K158_LV_Beispiel.X86'), 'K158_LV_Beispiel.X86', domParser()).boq;
}

export function exampleMeasurements() {
  return parseMeasurementFile(readExample('K158_Aufmass_Beispiel.json'), 'K158_Aufmass_Beispiel.json');
}
