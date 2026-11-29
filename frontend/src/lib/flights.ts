/**
 * One drone flight as Raven hands it to the processing: its date and its GeoTIFFs. The elevation
 * model (Höhenmodell) gives volumes and layer areas, and is needed from both flights to measure
 * what changed. The orthophoto is where manholes, gullies and kerbs are detected; it is needed
 * from the current flight, while the previous counts come from the previous takeoff.
 */
import type { RasterFile, RasterKind } from './geotiff.ts';

export interface Flight {
  /** YYYY-MM-DD, or '' until it is known. */
  date: string;
  elevation?: RasterFile;
  orthophoto?: RasterFile;
}

export const flightRasters = (f: Flight): RasterFile[] =>
  [f.elevation, f.orthophoto].filter((r): r is RasterFile => r !== undefined);

/** Adds a GeoTIFF to a flight, in place of one of the same kind; the date comes from the first file that has one. */
export function addRaster(flight: Flight | undefined, raster: RasterFile): Flight {
  return { ...flight, date: flight?.date || raster.date, [raster.kind]: raster };
}

/** Removes a GeoTIFF; a flight without any is no flight. */
export function removeRaster(flight: Flight, kind: RasterKind): Flight | undefined {
  const rest: Flight = { ...flight, [kind]: undefined };
  return flightRasters(rest).length ? rest : undefined;
}

/**
 * The K158 flights of the hackathon data set, for demonstrations without the files at hand. The
 * orthophoto of 05.11.2026 is as the data set describes it (its compression is assumed). The data
 * set has no elevation models; these two are what rasterising each flight's point cloud at 20 cm
 * gives, over the bounds its LAZ header states.
 */
export const EXAMPLE_FLIGHTS: { previous: Flight; current: Flight } = {
  previous: {
    date: '2026-01-15',
    elevation: {
      fileName: 'K158_2026-01-15_DOM.tif',
      sizeBytes: 298_000_000,
      kind: 'elevation',
      bigTiff: false,
      width: 9_997,
      height: 13_418,
      bands: 1,
      bits: 32,
      sampleFormat: 'float',
      compression: 'Deflate',
      georeferenced: true,
      pixelSizeM: 0.2,
      areaKm2: 5.366,
      software: '',
      crsName: 'ETRS89 / UTM zone 32N',
      epsg: 25832,
      date: '2026-01-15',
    },
  },
  current: {
    date: '2026-11-05',
    elevation: {
      fileName: 'K158_2026-11-05_DOM.tif',
      sizeBytes: 412_000_000,
      kind: 'elevation',
      bigTiff: false,
      width: 13_207,
      height: 14_047,
      bands: 1,
      bits: 32,
      sampleFormat: 'float',
      compression: 'Deflate',
      georeferenced: true,
      pixelSizeM: 0.2,
      areaKm2: 7.421,
      software: '',
      crsName: 'ETRS89 / UTM zone 32N',
      epsg: 25832,
      date: '2026-11-05',
    },
    orthophoto: {
      fileName: 'K158_2026-11-05.tif',
      sizeBytes: 8_200_000_000,
      kind: 'orthophoto',
      bigTiff: true,
      width: 110_984,
      height: 113_547,
      bands: 4,
      bits: 8,
      sampleFormat: 'uint',
      compression: 'Deflate',
      georeferenced: true,
      pixelSizeM: 0.025,
      areaKm2: 7.876,
      software: '',
      crsName: 'ETRS89 / UTM zone 32N',
      epsg: 25832,
      date: '2026-11-05',
    },
  },
};
