import { X } from 'lucide-react';
import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react';
import { RavenMark } from './brand.tsx';
import { ExportPanel } from './components/ExportPanel.tsx';
import { Header } from './components/Header.tsx';
import { ImportView, type FlightSelection } from './components/ImportView.tsx';
import { ProcessingView } from './components/ProcessingView.tsx';
import { QuantitiesTable, type Focus } from './components/QuantitiesTable.tsx';
import { RiskList } from './components/RiskList.tsx';
import { StartScreen } from './components/StartScreen.tsx';
import { Summary } from './components/Summary.tsx';
import { makeFormat } from './format.ts';
import { I18nContext, translator, type Lang } from './i18n.ts';
import { summarize, type Overrides } from './lib/billing.ts';
import { BoQReadError, flattenItems, readBoQ } from './lib/gaeb/readBoQ.ts';
import { MeasurementReadError, parseMeasurementFile } from './lib/measurements.ts';
import { runBackend, type SitePreview } from './lib/backend.ts';
import type { FlightFile } from './lib/lasHeader.ts';
import { lineTotalCents } from './lib/numbers.ts';
import { COMPLETE, simulateProcessing, stageResults, type Progress } from './lib/pipeline.ts';
import { OffSiteError, processClouds } from './lib/processClouds.ts';
import { loadBundleFromFiles, loadBundleFromUrl, SiteBundleError, type SiteBundle } from './site/bundle.ts';
import { SiteEmpty, SiteView } from './site/SiteView.tsx';
import { findRisks, risksByMeasurement } from './lib/risks.ts';
import type { ContractBoQ, MeasurementSet, Risk } from './lib/types.ts';

type Tab = 'site' | 'quantities' | 'risks' | 'export';
/** Start page, choosing the flights, the (simulated) processing, and the bill. */
type View = 'start' | 'import' | 'processing' | 'results';
type Message = { kind: 'ok' | 'error'; text: string } | null;

const EXAMPLE_CONTRACT = 'K158_LV_Beispiel.X86';
const EXAMPLE_MEASUREMENTS = 'K158_Aufmass_Beispiel.json';
const LANG_KEY = 'raven-lang';

/** YYYY-MM-DD from a flight file name such as K158_2026-11-05.laz. */
function flightDate(name?: string): string | undefined {
  const m = name && /(\d{4})-?(\d{2})-?(\d{2})/.exec(name);
  return m ? `${m[1]}-${m[2]}-${m[3]}` : undefined;
}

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
  const [overrides, setOverrides] = useState<Overrides>({});
  const [tab, setTab] = useState<Tab>('quantities');
  const [view, setView] = useState<View>('start');
  const [flights, setFlights] = useState<FlightSelection>({});
  const [focus, setFocus] = useState<Focus | null>(null);
  const [message, setMessage] = useState<Message>(null);
  const [bundle, setBundle] = useState<SiteBundle | null>(null);
  const [bundleState, setBundleState] = useState<{ loading: boolean; error?: string }>({ loading: true });
  // The bundle as loaded; imported clouds are always measured against this, not against an earlier import.
  const baseBundle = useRef<SiteBundle | null>(null);
  const [fellBack, setFellBack] = useState(false);
  const [preview, setPreview] = useState<SitePreview | undefined>();
  const [focusRange, setFocusRange] = useState<{ from: number; to: number; key: number } | undefined>();
  // Set once imported flights were really measured (in the browser or on the server); a simulated fallback leaves it.
  const [measured, setMeasured] = useState(false);
  const isExample = !measured && (contract?.source === EXAMPLE_CONTRACT || set?.source === EXAMPLE_MEASUREMENTS);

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

  // The site bundle the drone processing wrote next to the app (git-ignored); none is fine.
  useEffect(() => {
    loadBundleFromUrl(`${import.meta.env.BASE_URL}local-site/`)
      .then((b) => {
        baseBundle.current = b;
        setBundle(b);
        setBundleState({ loading: false });
      })
      .catch((e) => setBundleState({ loading: false, error: e instanceof SiteBundleError && e.code === 'no_site_json' ? undefined : bundleErrorText(e) }));
  }, []); // eslint-disable-line react-hooks/exhaustive-deps

  // A bundle's measured quantities replace the example quantities (the example contract stays).
  useEffect(() => {
    if (bundle?.measurements && (!set || set.source === EXAMPLE_MEASUREMENTS)) setSet(bundle.measurements);
  }, [bundle, set]);

  const bundleErrorText = (e: unknown) =>
    i18n.t('siteError', { reason: e instanceof SiteBundleError ? `${e.code}${e.file ? ` (${e.file})` : ''}` : String(e) });

  const openFolder = async (files: FileList) => {
    setBundleState({ loading: true });
    try {
      const b = await loadBundleFromFiles(files);
      baseBundle.current = b;
      setBundle(b);
      setBundleState({ loading: false });
    } catch (e) {
      setBundleState({ loading: false, error: bundleErrorText(e) });
    }
  };

  const firstTab = (): Tab => (bundle ? 'site' : 'quantities');

  const openExampleBill = async () => {
    await loadExample();
    setTab(firstTab());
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
  const results = useMemo(
    () =>
      contract && set && flights.previous && flights.current
        ? stageResults({ previous: flights.previous, current: flights.current }, contract, set, risks)
        : null,
    [contract, set, risks, flights],
  );

  const startImport = () => {
    setMessage(null);
    setView('import');
  };
  const startProcessing = () => {
    setOverrides({});
    setFocus(null);
    setMessage(null);
    setFellBack(false);
    setView('processing');
  };
  // With a site bundle and real files, the points are read and measured here; otherwise the steps are simulated.
  const base = baseBundle.current;
  const prev = flights.previous;
  const cur = flights.current;
  const realRun =
    base && prev?.file && cur?.file
      ? (onProgress: (p: Progress) => void) => {
          const ctl = new AbortController();
          let stopSim = () => {};
          processClouds(base, { previous: prev, current: cur }, onProgress, ctl.signal)
            .then(({ bundle: b, set: s }) => {
              setBundle(b);
              setSet(s);
              setMeasured(true);
              onProgress(COMPLETE);
            })
            .catch((e) => {
              if (ctl.signal.aborted) return;
              // A banner, so the reason stays in view on the bill and the Site tab until dismissed.
              setFellBack(true);
              setMessage({
                kind: 'error',
                text: e instanceof OffSiteError ? i18n.t('offSiteNote', { file: e.message }) : i18n.t('cloudErrorNote', { error: e instanceof Error ? e.message : String(e) }),
              });
              stopSim = simulateProcessing(onProgress);
            });
          return () => {
            ctl.abort();
            stopSim();
          };
        }
      : undefined;
  // With design surfaces, the flights go to Raven's local server, which builds the whole site.
  const design = flights.design;
  const backendRun =
    design?.length && prev?.file && cur?.file
      ? (onProgress: (p: Progress) => void) => {
          const ctl = new AbortController();
          let stopSim = () => {};
          const picked = [flights.baseline, prev, cur].filter((f): f is FlightFile => Boolean(f?.file));
          setPreview(undefined);
          runBackend(
            {
              design,
              flights: picked.map((f) => ({ file: f.file!, name: f.fileName, date: f.date })),
              project: contract ? { name: contract.projectName, number: contract.projectNumber } : undefined,
            },
            onProgress,
            ctl.signal,
            undefined,
            (p) => {
              if (!ctl.signal.aborted) setPreview(p);
            },
          )
            .then(({ siteUrl }) => loadBundleFromUrl(siteUrl))
            .then((b) => {
              if (ctl.signal.aborted) return;
              setBundle(b);
              baseBundle.current = b;
              if (b.measurements) setSet(b.measurements);
              setMeasured(true);
              onProgress(COMPLETE);
            })
            .catch((e) => {
              if (ctl.signal.aborted) return;
              setFellBack(true);
              setPreview(undefined);
              setMessage({ kind: 'error', text: i18n.t('backendErrorNote', { error: e instanceof Error ? e.message : String(e) }) });
              stopSim = simulateProcessing(onProgress);
            });
          return () => {
            ctl.abort();
            stopSim();
          };
        }
      : undefined;
  const showBill = () => {
    setTab(firstTab());
    setView('results');
  };

  const initialPair = useMemo(() => {
    const ids = new Set(bundle?.flights.map((f) => f.id));
    const a = flightDate(flights.previous?.fileName);
    const b = flightDate(flights.current?.fileName);
    return a && b && ids.has(a) && ids.has(b) ? { a, b } : undefined;
  }, [bundle, flights]);

  const showOnMap = (from: number, to: number) => {
    setFocusRange({ from, to, key: Date.now() });
    setTab('site');
  };
  const showInBill = (from: number, to: number) => {
    const rows = (set?.measurements ?? []).filter((m) => m.stationFrom < to && m.stationTo > from).sort((x, y) => x.oz.localeCompare(y.oz));
    if (rows.length) setFocus({ oz: rows[0].oz, rowIds: rows.map((m) => m.id) });
    setTab('quantities');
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
          />
        )}
        {view === 'processing' && results && <ProcessingView results={results} fmt={fmt} onShowBill={showBill} run={backendRun ?? realRun} fellBack={fellBack} server={Boolean(backendRun)} preview={backendRun ? preview : undefined} />}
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
              {(['site', 'quantities', 'risks', 'export'] as Tab[]).map((id) => (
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
                  {t(id === 'site' ? 'tabSite' : id === 'quantities' ? 'tabQuantities' : id === 'risks' ? 'tabRisks' : 'tabExport')}
                  {id === 'risks' && openRisks > 0 && <span className="tab-count">{openRisks}</span>}
                </button>
              ))}
            </div>
            <section className="panel" role="tabpanel" id={`panel-${tab}`} aria-labelledby={`tab-${tab}`}>
              {/* Kept mounted while hidden so the pair, view and measurements survive a trip to the bill. */}
              {bundle && (
                <div hidden={tab !== 'site'}>
                  <SiteView bundle={bundle} fmt={fmt} initialPair={initialPair} focusRange={focusRange} onShowInBill={showInBill} />
                </div>
              )}
              {tab === 'site' &&
                (bundle ? null : bundleState.loading ? (
                  <div className="empty">{t('siteLoading')}</div>
                ) : (
                  <SiteEmpty onOpenFolder={openFolder} error={bundleState.error} />
                ))}
              {tab === 'quantities' && (
                <QuantitiesTable
                  summary={summary}
                  byRow={byRow}
                  fmt={fmt}
                  focus={focus}
                  onToggle={(id, include) => setOverrides((o) => ({ ...o, [id]: include }))}
                  onShowOnMap={bundle ? showOnMap : undefined}
                />
              )}
              {tab === 'risks' && <RiskList risks={risks} items={itemsByOz} fmt={fmt} onShow={showRisk} />}
              {tab === 'export' && <ExportPanel contract={contract} set={set} summary={summary} fmt={fmt} />}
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
