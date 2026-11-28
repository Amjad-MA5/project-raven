import { ArrowLeft, ArrowRight, FileCode2, Layers, ScanLine, TriangleAlert, Upload } from 'lucide-react';
import { useRef, useState, type DragEvent } from 'react';
import type { Format } from '../format.ts';
import { useI18n } from '../i18n.ts';
import { flattenItems } from '../lib/gaeb/readBoQ.ts';
import { areaKm2, EXAMPLE_FLIGHTS, readFlightFile, type FlightFile } from '../lib/lasHeader.ts';
import type { ContractBoQ } from '../lib/types.ts';

export interface FlightSelection {
  /** An earlier flight as the starting ground, for the quantities at completion. */
  baseline?: FlightFile;
  previous?: FlightFile;
  current?: FlightFile;
  /** Design surfaces (LandXML); with them, the flights are processed on the local server. */
  design?: File[];
}

interface Props {
  contract: ContractBoQ | null;
  flights: FlightSelection;
  fmt: Format;
  onFlights: (flights: FlightSelection) => void;
  onContractFile: (file: File) => void;
  onError: (text: string) => void;
  onStart: () => void;
  onBack: () => void;
}

type Slot = 'baseline' | 'previous' | 'current';

const SLOT_TEXT = {
  baseline: ['flightBaseline', 'flightBaselineHint'],
  previous: ['flightPrevious', 'flightPreviousHint'],
  current: ['flightCurrent', 'flightCurrentHint'],
} as const;

function FlightSlot({ slot, flight, fmt, onFile, onDate }: {
  slot: Slot;
  flight?: FlightFile;
  fmt: Format;
  onFile: (file: File) => void;
  onDate: (date: string) => void;
}) {
  const { t } = useI18n();
  const input = useRef<HTMLInputElement>(null);
  const [over, setOver] = useState(false);
  const drop = (e: DragEvent) => {
    e.preventDefault();
    setOver(false);
    const file = e.dataTransfer.files?.[0];
    if (file) onFile(file);
  };
  return (
    <section
      className={`flight${over ? ' is-over' : ''}${flight ? ' has-file' : ''}`}
      onDragOver={(e) => { e.preventDefault(); setOver(true); }}
      onDragLeave={() => setOver(false)}
      onDrop={drop}
    >
      <header className="flight-head">
        <div>
          <h2>{t(SLOT_TEXT[slot][0])}</h2>
          <span className="muted">{t(SLOT_TEXT[slot][1])}</span>
        </div>
        {flight && (
          <button type="button" className="btn" onClick={() => input.current?.click()}>
            {t('replaceFile')}
          </button>
        )}
      </header>
      {flight ? (
        <div key={flight.fileName} className="flight-card enter">
          <div className="flight-name">
            <ScanLine size={16} aria-hidden /> <span className="mono">{flight.fileName}</span>
          </div>
          <div className="flight-points">{t('filePoints', { n: fmt.num(flight.pointCount, 0) })}</div>
          <ul className="flight-facts">
            <li>{t('fileArea', { km2: fmt.num(areaKm2(flight), 1) })} · {fmt.num(flight.sizeBytes / 1e9, 2)} GB</li>
            <li>{t('fileFormat', { version: flight.version, kind: t(flight.compressed ? 'compressedLaz' : 'uncompressedLas') })}</li>
            {flight.software && <li>{t('fileSoftware', { software: flight.software })}</li>}
            <li className={flight.crsName ? '' : 'warn'}>
              {flight.crsName ? t('fileCrs', { crs: flight.crsName }) : t('fileCrsMissing')}
            </li>
          </ul>
          <label className="field flight-date">
            <span>{t('flightDate')}</span>
            <input id={`date-${slot}`} type="date" value={flight.date} onChange={(e) => onDate(e.target.value)} />
          </label>
        </div>
      ) : (
        <button type="button" className="dropzone" onClick={() => input.current?.click()}>
          <Upload size={22} aria-hidden />
          <strong>{t('chooseFile')}</strong>
          <span className="muted">{t('dropHint')}</span>
        </button>
      )}
      <input
        ref={input}
        type="file"
        accept=".las,.laz,.LAS,.LAZ"
        hidden
        onChange={(e) => {
          const file = e.target.files?.[0];
          if (file) onFile(file);
          e.target.value = '';
        }}
      />
    </section>
  );
}

export function ImportView({ contract, flights, fmt, onFlights, onContractFile, onError, onStart, onBack }: Props) {
  const { t } = useI18n();
  const contractInput = useRef<HTMLInputElement>(null);
  const designInput = useRef<HTMLInputElement>(null);

  const setFile = async (slot: Slot, file: File) => {
    try {
      const flight = await readFlightFile(file);
      onFlights({ ...flights, [slot]: flight });
    } catch {
      onError(t('err_las', { file: file.name }));
    }
  };
  const setDate = (slot: Slot, date: string) => {
    const flight = flights[slot];
    if (flight) onFlights({ ...flights, [slot]: { ...flight, date } });
  };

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
        <FlightSlot slot="previous" flight={flights.previous} fmt={fmt} onFile={(f) => setFile('previous', f)} onDate={(d) => setDate('previous', d)} />
        <FlightSlot slot="current" flight={flights.current} fmt={fmt} onFile={(f) => setFile('current', f)} onDate={(d) => setDate('current', d)} />
        <FlightSlot slot="baseline" flight={flights.baseline} fmt={fmt} onFile={(f) => setFile('baseline', f)} onDate={(d) => setDate('baseline', d)} />
      </div>

      <div className="import-foot">
        <button type="button" className="btn" onClick={() => onFlights({ ...EXAMPLE_FLIGHTS })}>
          <ScanLine size={15} aria-hidden /> {t('useExampleFlights')}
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
        <div className="contract-line">
          <Layers size={16} aria-hidden />
          <span>
            <span className="muted">{t('designLabel')}: </span>
            <span className="mono">{flights.design?.length ? flights.design.map((f) => f.name).join(', ') : '–'}</span>
          </span>
          <button type="button" className="link" onClick={() => designInput.current?.click()}>
            {t(flights.design?.length ? 'replaceFile' : 'chooseDesign')}
          </button>
          {flights.design?.length ? (
            <button type="button" className="link" onClick={() => onFlights({ ...flights, design: undefined })}>
              {t('removeDesign')}
            </button>
          ) : null}
          <input
            ref={designInput}
            type="file"
            accept=".xml,.XML"
            multiple
            hidden
            onChange={(e) => {
              const files = Array.from(e.target.files ?? []);
              if (files.length) onFlights({ ...flights, design: files });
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
