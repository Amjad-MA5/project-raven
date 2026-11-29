import { ArrowLeft, ArrowRight, FileCode2, Image as ImageIcon, Images, Mountain, TriangleAlert, Upload, X } from 'lucide-react';
import { useRef, useState, type Dispatch, type DragEvent, type SetStateAction } from 'react';
import type { Format } from '../format.ts';
import { useI18n } from '../i18n.ts';
import { addRaster, EXAMPLE_FLIGHTS, flightRasters, removeRaster, type Flight } from '../lib/flights.ts';
import { flattenItems } from '../lib/gaeb/readBoQ.ts';
import { readRasterFile, type RasterFile, type RasterKind } from '../lib/geotiff.ts';
import type { ContractBoQ } from '../lib/types.ts';
import { Term } from './Term.tsx';

export interface FlightSelection {
  previous?: Flight;
  current?: Flight;
}

interface Props {
  contract: ContractBoQ | null;
  flights: FlightSelection;
  fmt: Format;
  onFlights: Dispatch<SetStateAction<FlightSelection>>;
  onContractFile: (file: File) => void;
  onError: (text: string) => void;
  onStart: () => void;
  onBack: () => void;
}

type Slot = 'previous' | 'current';

function RasterCard({ raster, fmt, onRemove }: { raster: RasterFile; fmt: Format; onRemove: () => void }) {
  const { t } = useI18n();
  const elevation = raster.kind === 'elevation';
  const container = raster.georeferenced ? (raster.bigTiff ? 'GeoTIFF (BigTIFF)' : 'GeoTIFF') : raster.bigTiff ? 'BigTIFF' : 'TIFF';
  const sample = elevation
    ? t(raster.sampleFormat === 'float' ? 'sampleFloat' : 'sampleInt', { bits: raster.bits })
    : t('sampleBands', {
        bands: raster.bands === 1 ? t('bandsGrey') : raster.bands === 3 ? 'RGB' : raster.bands === 4 ? 'RGBA' : t('bandsN', { n: raster.bands }),
        bits: raster.bits,
      });
  const size = [
    `${fmt.num(raster.width, 0)} × ${fmt.num(raster.height, 0)} px`,
    raster.areaKm2 > 0 ? t('fileArea', { km2: fmt.num(raster.areaKm2, raster.areaKm2 < 1 ? 2 : 1) }) : '',
    raster.sizeBytes >= 1e9 ? `${fmt.num(raster.sizeBytes / 1e9, 2)} GB` : `${fmt.num(raster.sizeBytes / 1e6, 0)} MB`,
  ].filter(Boolean);
  return (
    <li className="raster enter">
      <div className="raster-head">
        <span className="raster-kind">
          {elevation ? <Mountain size={16} aria-hidden /> : <ImageIcon size={16} aria-hidden />}
          <Term text={t(elevation ? 'rasterElevation' : 'rasterOrthophoto')} />
        </span>
        <button type="button" className="btn icon-btn" aria-label={t('removeFile', { file: raster.fileName })} onClick={onRemove}>
          <X size={14} aria-hidden />
        </button>
      </div>
      <div className="flight-name mono">{raster.fileName}</div>
      {raster.pixelSizeM > 0 && (
        <div className="flight-points">{t('filePixelSize', { cm: fmt.num(raster.pixelSizeM * 100, 1) })}</div>
      )}
      <ul className="flight-facts">
        <li>{size.join(' · ')}</li>
        <li>{[container, sample, raster.compression === 'none' ? t('uncompressed') : raster.compression].join(', ')}</li>
        {raster.software && <li>{t('fileSoftware', { software: raster.software })}</li>}
        {raster.georeferenced ? (
          <li className={raster.crsName ? '' : 'warn'}>
            {raster.crsName ? t('fileCrs', { crs: raster.crsName }) : t('fileCrsMissing')}
          </li>
        ) : (
          <li className="warn">{t('fileNoGeoref')}</li>
        )}
      </ul>
    </li>
  );
}

function FlightSlot({ slot, flight, fmt, onFiles, onRemove, onDate }: {
  slot: Slot;
  flight?: Flight;
  fmt: Format;
  onFiles: (files: File[]) => void;
  onRemove: (kind: RasterKind) => void;
  onDate: (date: string) => void;
}) {
  const { t } = useI18n();
  const input = useRef<HTMLInputElement>(null);
  const [over, setOver] = useState(false);
  const drop = (e: DragEvent) => {
    e.preventDefault();
    setOver(false);
    const files = [...(e.dataTransfer.files ?? [])];
    if (files.length) onFiles(files);
  };
  // Volumes need the elevation models of both flights; detection needs the current orthophoto.
  const missing = flight && [
    !flight.elevation && 'missingElevation',
    slot === 'current' && !flight.orthophoto && 'missingOrthophoto',
  ].filter((k): k is 'missingElevation' | 'missingOrthophoto' => Boolean(k));
  return (
    <section
      className={`flight${over ? ' is-over' : ''}${flight ? ' has-file' : ''}`}
      onDragOver={(e) => { e.preventDefault(); setOver(true); }}
      onDragLeave={() => setOver(false)}
      onDrop={drop}
    >
      <header className="flight-head">
        <div>
          <h2>{t(slot === 'previous' ? 'flightPrevious' : 'flightCurrent')}</h2>
          <span className="muted">{t(slot === 'previous' ? 'flightPreviousHint' : 'flightCurrentHint')}</span>
        </div>
        {flight && (
          <button type="button" className="btn" onClick={() => input.current?.click()}>
            {t('addFiles')}
          </button>
        )}
      </header>
      {flight ? (
        <div className="flight-card">
          <ul className="rasters">
            {flightRasters(flight).map((r) => (
              <RasterCard key={`${r.kind}-${r.fileName}`} raster={r} fmt={fmt} onRemove={() => onRemove(r.kind)} />
            ))}
          </ul>
          {missing?.map((key) => (
            <p key={key} className="raster-missing">
              <TriangleAlert size={14} aria-hidden /> {t(key)}
            </p>
          ))}
          <label className="field flight-date">
            <span>{t('flightDate')}</span>
            <input id={`date-${slot}`} type="date" value={flight.date} onChange={(e) => onDate(e.target.value)} />
          </label>
        </div>
      ) : (
        <button type="button" className="dropzone" onClick={() => input.current?.click()}>
          <Upload size={22} aria-hidden />
          <strong>{t('chooseFile')}</strong>
          <span className="muted">{t(slot === 'previous' ? 'dropHintPrevious' : 'dropHintCurrent')}</span>
        </button>
      )}
      <input
        ref={input}
        type="file"
        accept=".tif,.tiff,.TIF,.TIFF,image/tiff"
        multiple
        hidden
        onChange={(e) => {
          const files = [...(e.target.files ?? [])];
          if (files.length) onFiles(files);
          e.target.value = '';
        }}
      />
    </section>
  );
}

export function ImportView({ contract, flights, fmt, onFlights, onContractFile, onError, onStart, onBack }: Props) {
  const { t } = useI18n();
  const contractInput = useRef<HTMLInputElement>(null);

  const addFiles = async (slot: Slot, files: File[]) => {
    const read = await Promise.all(files.map((file) => readRasterFile(file).catch(() => file)));
    const rasters = read.filter((r): r is RasterFile => !(r instanceof File));
    const failed = read.filter((r): r is File => r instanceof File);
    if (failed.length) onError(t('err_tiff', { file: failed.map((f) => f.name).join(', ') }));
    if (rasters.length) onFlights((f) => ({ ...f, [slot]: rasters.reduce(addRaster, f[slot]) }));
  };
  const remove = (slot: Slot, kind: RasterKind) =>
    onFlights((f) => {
      const flight = f[slot];
      return flight ? { ...f, [slot]: removeRaster(flight, kind) } : f;
    });
  const setDate = (slot: Slot, date: string) =>
    onFlights((f) => {
      const flight = f[slot];
      return flight ? { ...f, [slot]: { ...flight, date } } : f;
    });

  const ready = Boolean(flights.previous && flights.current && contract);
  const reversed = Boolean(
    flights.previous?.date && flights.current?.date && flights.previous.date >= flights.current.date,
  );
  const itemCount = contract ? flattenItems(contract).length : 0;

  return (
    <section className="import">
      <div className="import-head enter">
        <button type="button" className="link back" onClick={onBack}>
          <ArrowLeft size={15} aria-hidden /> {t('back')}
        </button>
        <h1>{t('importTitle')}</h1>
        <p className="lead">{t('importLead')}</p>
      </div>

      <div className="flights stagger">
        {(['previous', 'current'] as Slot[]).map((slot) => (
          <FlightSlot
            key={slot}
            slot={slot}
            flight={flights[slot]}
            fmt={fmt}
            onFiles={(files) => void addFiles(slot, files)}
            onRemove={(kind) => remove(slot, kind)}
            onDate={(d) => setDate(slot, d)}
          />
        ))}
      </div>

      <div className="import-foot">
        <button type="button" className="btn" onClick={() => onFlights({ ...EXAMPLE_FLIGHTS })}>
          <Images size={15} aria-hidden /> {t('useExampleFlights')}
        </button>
        <div className="contract-line">
          <FileCode2 size={16} aria-hidden />
          <span>
            <span className="muted">{t('contractLabel')}: </span>
            {contract ? t('contractInfo', { label: contract.boqLabel, n: itemCount }) : '–'}
          </span>
          <button type="button" className="link" onClick={() => contractInput.current?.click()}>
            {t('changeContract')}
          </button>
          <input
            ref={contractInput}
            type="file"
            accept=".x86,.x83,.x84,.xml,.X86,.X83,.X84"
            hidden
            onChange={(e) => {
              const f = e.target.files?.[0];
              if (f) onContractFile(f);
              e.target.value = '';
            }}
          />
        </div>
      </div>

      {reversed && (
        <div className="notice notice-warning">
          <TriangleAlert size={15} aria-hidden />
          <p>{t('datesOrder')}</p>
        </div>
      )}

      <div className="actions start-row">
        <button type="button" className="btn btn-primary btn-large" disabled={!ready} onClick={onStart}>
          {t('startAnalysis')} <ArrowRight size={18} aria-hidden />
        </button>
        {!ready && <span className="muted">{t('needBothFlights')}</span>}
      </div>
    </section>
  );
}
