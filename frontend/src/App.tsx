import { X } from 'lucide-react';
import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react';
import { RavenMark } from './brand.tsx';
import { ExportPanel } from './components/ExportPanel.tsx';
import { Header } from './components/Header.tsx';
import { ImportView, type FlightSelection } from './components/ImportView.tsx';
import { DetectionsPanel } from './components/DetectionsPanel.tsx';
import { ProcessingView } from './components/ProcessingView.tsx';
import { QuantitiesTable, type Focus } from './components/QuantitiesTable.tsx';
import { RiskList } from './components/RiskList.tsx';
import { StandardsPanel } from './components/StandardsPanel.tsx';
import { StartScreen } from './components/StartScreen.tsx';
import { Summary } from './components/Summary.tsx';
import { Term } from './components/Term.tsx';
import { makeFormat } from './format.ts';
import { I18nContext, translator, type Lang } from './i18n.ts';
import { summarize, type Overrides } from './lib/billing.ts';
import { BoQReadError, flattenItems, readBoQ } from './lib/gaeb/readBoQ.ts';
import { MeasurementReadError, parseMeasurementFile } from './lib/measurements.ts';
import { lineTotalCents } from './lib/numbers.ts';
import { stageResults } from './lib/pipeline.ts';
import { jobRequest } from './lib/processing/request.ts';
import type { JobEvidence } from './lib/processing/api.ts';
import { demoRun, serviceRun, type Run } from './lib/processing/run.ts';
import { useService } from './lib/processing/useService.ts';
import { findRisks, risksByMeasurement } from './lib/risks.ts';
import type { ContractBoQ, MeasurementSet, Risk } from './lib/types.ts';

type Tab = 'quantities' | 'risks' | 'standards' | 'export' | 'detections';
/** Start page, choosing the flights, the (simulated) processing, and the bill. */
type View = 'start' | 'import' | 'processing' | 'results';
type Message = { kind: 'ok' | 'error'; text: string } | null;

const TAB_LABEL = {
  quantities: 'tabQuantities',
  risks: 'tabRisks',
  standards: 'tabStandards',
  export: 'tabExport',
  detections: 'tabDetections',
} as const;

const EXAMPLE_CONTRACT = 'K158_LV_Beispiel.X86';
const EXAMPLE_MEASUREMENTS = 'K158_Aufmass_Beispiel.json';
const LANG_KEY = 'raven-lang';

function storedLang(): Lang {
  try {
    const v = localStorage.getItem(LANG_KEY);
    if (v === 'de' || v === 'en') return v;
  } catch {
    /* storage unavailable */
  }
  return navigator.language?.toLowerCase().startsWith('de') ? 'de' : 'en';
}

/** GAEB files may declare another encoding than UTF-8 (often ISO-8859-1); decode as declared. */
async function readXmlText(file: File): Promise<string> {
  const bytes = new Uint8Array(await file.arrayBuffer());
  const head = new TextDecoder('ascii').decode(bytes.slice(0, 200));
  const declared = /encoding=["']([\w.-]+)["']/i.exec(head)?.[1];
  try {
    return new TextDecoder(declared ?? 'utf-8').decode(bytes);
  } catch {
    return new TextDecoder('utf-8').decode(bytes);
  }
}

export function App() {
  const [lang, setLang] = useState<Lang>(storedLang);
  const i18n = useMemo(() => translator(lang), [lang]);
  const [contract, setContract] = useState<ContractBoQ | null>(null);
  const [set, setSet] = useState<MeasurementSet | null>(null);
  /** The detected objects behind a service job's counts; null for files, the example and the demo. */
  const [evidence, setEvidence] = useState<JobEvidence | null>(null);
  const [overrides, setOverrides] = useState<Overrides>({});
  const [tab, setTab] = useState<Tab>('quantities');
  const [view, setView] = useState<View>('start');
  const [flights, setFlights] = useState<FlightSelection>({});
  const [focus, setFocus] = useState<Focus | null>(null);
  const [message, setMessage] = useState<Message>(null);
  const [service, serviceActions] = useService();
  const [run, setRun] = useState<{ run: Run; note: string } | null>(null);
  // Prepared quantities: the example file, or a service that only simulated its steps.
  const isExample = contract?.source === EXAMPLE_CONTRACT || set?.source === EXAMPLE_MEASUREMENTS || set?.simulated === true;

  const fmt = useMemo(() => makeFormat(i18n.locale, contract?.currency ?? 'EUR'), [i18n.locale, contract?.currency]);

  useEffect(() => {
    document.documentElement.lang = lang;
    try {
      localStorage.setItem(LANG_KEY, lang);
    } catch {
      /* storage unavailable */
    }
  }, [lang]);

  const errorText = useCallback(
    (e: unknown) => {
      if (e instanceof BoQReadError) return i18n.t(`err_${e.message}` as 'err_not_xml');
      if (e instanceof MeasurementReadError) {
        const rows = e.rows.slice(0, 8).join('; ') + (e.rows.length > 8 ? ' …' : '');
        return i18n.t(`err_${e.code}` as 'err_bad_rows', { rows });
      }
      return i18n.t('err_unknown');
    },
    [i18n],
  );

  const loadExample = useCallback(async () => {
    try {
      const base = import.meta.env.BASE_URL;
      const [x86, json] = await Promise.all([
        fetch(`${base}example/${EXAMPLE_CONTRACT}`).then((r) => r.text()),
        fetch(`${base}example/${EXAMPLE_MEASUREMENTS}`).then((r) => r.text()),
      ]);
      setContract(readBoQ(x86, EXAMPLE_CONTRACT).boq);
      setSet(parseMeasurementFile(json, EXAMPLE_MEASUREMENTS));
      setEvidence(null);
      setOverrides({});
      setFocus(null);
      setMessage(null);
    } catch (e) {
      setMessage({ kind: 'error', text: errorText(e) });
    }
  }, [errorText]);

  // Every view starts at the top of the page.
  useEffect(() => {
    window.scrollTo(0, 0);
  }, [view]);

  // Load the example once on start; the start page then offers to import flights or open the bill.
  useEffect(() => {
    void loadExample();
  }, []); // eslint-disable-line react-hooks/exhaustive-deps

  const openExampleBill = async () => {
    await loadExample();
    setTab('quantities');
    setView('results');
  };

  const onContractFile = async (file: File) => {
    try {
      setContract(readBoQ(await readXmlText(file), file.name).boq);
      setMessage({ kind: 'ok', text: i18n.t('loaded', { file: file.name }) });
    } catch (e) {
      setMessage({ kind: 'error', text: `${file.name}: ${errorText(e)}` });
    }
  };

  const onMeasurementFile = async (file: File) => {
    try {
      setSet(parseMeasurementFile(await file.text(), file.name));
      setEvidence(null);
      setOverrides({});
      setFocus(null);
      setView('results');
      setTab('quantities');
      setMessage({ kind: 'ok', text: i18n.t('loaded', { file: file.name }) });
    } catch (e) {
      setMessage({ kind: 'error', text: `${file.name}: ${errorText(e)}` });
    }
  };

  const risks = useMemo(() => (contract && set ? findRisks(contract, set) : []), [contract, set]);
  const byRow = useMemo(() => risksByMeasurement(risks), [risks]);
  const summary = useMemo(
    () => (contract && set ? summarize(contract, set, risks, byRow, overrides) : null),
    [contract, set, risks, byRow, overrides],
  );
  const itemsByOz = useMemo(
    () => new Map(contract ? flattenItems(contract).map(({ item }) => [item.oz, item]) : []),
    [contract],
  );
  const contractValueCents = useMemo(
    () => [...itemsByOz.values()].reduce((sum, item) => sum + lineTotalCents(item.qty, item.unitPrice), 0),
    [itemsByOz],
  );
  const openRisks = risks.filter((r) => r.severity !== 'info').length;
  // The step results come from the measurements the run produced, so they are the bill's numbers.
  const resultsFor = useCallback(
    (measured: MeasurementSet) =>
      contract && flights.previous && flights.current
        ? stageResults({ previous: flights.previous, current: flights.current }, contract, measured, findRisks(contract, measured))
        : null,
    [contract, flights],
  );

  const startImport = () => {
    setMessage(null);
    setView('import');
  };
  /** Starts on the click, not when a view mounts, so a job goes to the service once. */
  const startProcessing = () => {
    if (!contract || !flights.previous || !flights.current) return;
    run?.run.stop();
    setOverrides({});
    setFocus(null);
    setMessage(null);
    setEvidence(null);
    const { health, client } = service;
    if (service.status === 'connected' && client && health) {
      const next = serviceRun(client, jobRequest({ previous: flights.previous, current: flights.current }, contract));
      next.result.then(
        (measured) => {
          setSet(measured);
          setOverrides({});
          setFocus(null);
        },
        () => {},
      );
      void next.evidence.then((found) => setEvidence(found?.items.length ? found : null));
      const note = health.pipeline.simulated
        ? i18n.t('serviceSimulatedRun')
        : i18n.t('serviceRunning', { pipeline: health.pipeline.name, device: health.device });
      setRun({ run: next, note });
    } else if (set) {
      setRun({ run: demoRun(set), note: i18n.t('simulatedNote') });
    } else {
      return;
    }
    setView('processing');
  };
  const leaveProcessing = () => {
    run?.run.stop();
    setRun(null);
    setView('import');
  };
  const showBill = () => {
    setTab('quantities');
    setView('results');
  };

  // One indicator slides under the selected tab; it jumps into place first, then animates.
  const tabsRef = useRef<HTMLDivElement>(null);
  const [indicator, setIndicator] = useState<{ x: number; w: number; animate: boolean } | null>(null);
  useLayoutEffect(() => {
    const list = tabsRef.current;
    if (!list) {
      setIndicator(null);
      return;
    }
    const measure = (animate: boolean) => {
      const el = list.querySelector<HTMLElement>('[aria-selected="true"]');
      if (el) setIndicator({ x: el.offsetLeft, w: el.offsetWidth, animate });
    };
    measure(false);
    const ro = new ResizeObserver(() => measure(false));
    ro.observe(list);
    return () => ro.disconnect();
  }, [view, lang, openRisks, summary !== null]);
  useLayoutEffect(() => {
    const el = tabsRef.current?.querySelector<HTMLElement>('[aria-selected="true"]');
    if (el) setIndicator({ x: el.offsetLeft, w: el.offsetWidth, animate: true });
  }, [tab]);

  const showRisk = (risk: Risk) => {
    if (!risk.oz) return;
    setFocus({ oz: risk.oz, rowIds: risk.measurementIds });
    setTab('quantities');
  };

  const { t } = i18n;
  return (
    <I18nContext.Provider value={i18n}>
      <Header
        contract={contract}
        set={set}
        fmt={fmt}
        onContractFile={onContractFile}
        onMeasurementFile={onMeasurementFile}
        onExample={openExampleBill}
        onLang={setLang}
        onImport={view === 'import' || view === 'processing' ? undefined : startImport}
        onHome={() => view !== 'processing' && setView('start')}
      />
      <main className="wrap">
        {message && (
          <div className={`banner banner-${message.kind}`} role={message.kind === 'error' ? 'alert' : 'status'}>
            <p>{message.text}</p>
            <button type="button" aria-label={t('dismiss')} onClick={() => setMessage(null)}>
              <X size={16} />
            </button>
          </div>
        )}
        {view === 'start' && <StartScreen onImport={startImport} onExample={openExampleBill} />}
        {view === 'import' && (
          <ImportView
            contract={contract}
            flights={flights}
            fmt={fmt}
            onFlights={setFlights}
            onContractFile={onContractFile}
            onError={(text) => setMessage({ kind: 'error', text })}
            onStart={startProcessing}
            onBack={() => setView('start')}
            service={service}
            serviceActions={serviceActions}
          />
        )}
        {view === 'processing' && run && (
          <ProcessingView run={run.run} resultsFor={resultsFor} note={run.note} fmt={fmt} onShowBill={showBill} onBack={leaveProcessing} />
        )}
        {view === 'results' && isExample && (
          <div className="banner banner-example">
            <p>{t('exampleBanner')}</p>
          </div>
        )}
        {view !== 'results' ? null : contract && set && summary ? (
          <div className="enter">
            <Summary summary={summary} set={set} risks={risks} contractValueCents={contractValueCents} fmt={fmt} />
            <div className="tabs" role="tablist" ref={tabsRef}>
              {indicator && (
                <span
                  className={`tab-indicator${indicator.animate ? ' is-ready' : ''}`}
                  style={{ transform: `translateX(${indicator.x}px) scaleX(${indicator.w})` }}
                  aria-hidden
                />
              )}
              {(['quantities', 'risks', 'standards', 'export', ...(evidence ? ['detections'] : [])] as Tab[]).map((id) => (
                <button
                  key={id}
                  type="button"
                  role="tab"
                  id={`tab-${id}`}
                  aria-selected={tab === id}
                  aria-controls={`panel-${id}`}
                  className="tab"
                  onClick={() => setTab(id)}
                >
                  <Term text={t(TAB_LABEL[id])} />
                  {id === 'risks' && openRisks > 0 && <span className="tab-count">{openRisks}</span>}
                </button>
              ))}
            </div>
            <section className="panel" role="tabpanel" id={`panel-${tab}`} aria-labelledby={`tab-${tab}`}>
              {tab === 'quantities' && (
                <QuantitiesTable
                  summary={summary}
                  byRow={byRow}
                  fmt={fmt}
                  focus={focus}
                  onToggle={(id, include) => setOverrides((o) => ({ ...o, [id]: include }))}
                />
              )}
              {tab === 'risks' && <RiskList risks={risks} items={itemsByOz} fmt={fmt} onShow={showRisk} />}
              {tab === 'standards' && <StandardsPanel summary={summary} />}
              {tab === 'export' && <ExportPanel contract={contract} set={set} summary={summary} risks={risks} fmt={fmt} />}
              {tab === 'detections' && evidence && <DetectionsPanel evidence={evidence} fmt={fmt} />}
            </section>
          </div>
        ) : (
          <div className="empty">{t('noData')}</div>
        )}
      </main>
      <footer className="wrap">
        <div className="footer">
          <RavenMark size={26} />
          <span className="footer-name">Project Raven</span>
          <span className="brand-line">{t('brandLine')}</span>
          <span className="footer-event">{t('footerEvent')}</span>
        </div>
      </footer>
    </I18nContext.Provider>
  );
}
