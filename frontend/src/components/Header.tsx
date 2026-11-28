import { ChevronDown, Database, FileCode2, FileSpreadsheet, Monitor, Moon, ScanLine, Sun, Upload } from 'lucide-react';
import { useEffect, useRef, useState, type ReactNode } from 'react';
import { RavenMark } from '../brand.tsx';
import { useI18n, type Lang } from '../i18n.ts';
import { useTheme, type ThemePref } from '../theme.ts';
import type { Format } from '../format.ts';
import type { ContractBoQ, MeasurementSet } from '../lib/types.ts';

interface Props {
  contract: ContractBoQ | null;
  set: MeasurementSet | null;
  fmt: Format;
  onContractFile: (file: File) => void;
  onMeasurementFile: (file: File) => void;
  onExample: () => void;
  onLang: (lang: Lang) => void;
  /** Starts a takeoff from point clouds; hidden while one is being set up or processed. */
  onImport?: () => void;
  onHome: () => void;
}

export function Header({ contract, set, fmt, onContractFile, onMeasurementFile, onExample, onLang, onImport, onHome }: Props) {
  const i18n = useI18n();
  const { t } = i18n;
  const [theme, setTheme] = useTheme();
  const [open, setOpen] = useState(false);
  const menuRef = useRef<HTMLDivElement>(null);
  const contractInput = useRef<HTMLInputElement>(null);
  const measurementInput = useRef<HTMLInputElement>(null);

  useEffect(() => {
    if (!open) return;
    const close = (e: MouseEvent | KeyboardEvent) => {
      if (e instanceof KeyboardEvent ? e.key === 'Escape' : !menuRef.current?.contains(e.target as Node)) setOpen(false);
    };
    document.addEventListener('mousedown', close);
    document.addEventListener('keydown', close);
    return () => {
      document.removeEventListener('mousedown', close);
      document.removeEventListener('keydown', close);
    };
  }, [open]);

  const pick = (input: HTMLInputElement | null) => {
    setOpen(false);
    input?.click();
  };
  const projectName = set?.project.name || contract?.projectName;
  const projectNumber = set?.project.number || contract?.projectNumber;

  return (
    <header className="header">
      <div className="wrap">
        <button type="button" className="brand" onClick={onHome} aria-label="Project Raven">
          <RavenMark size={34} className="brand-logo" />
          <span className="brand-name">Raven</span>
          <span className="brand-tag">{t('tagline')}</span>
        </button>
        {projectName && (
          <div className="project">
            <span className="project-name">
              {projectName}
              {projectNumber && <span className="muted"> · {projectNumber}</span>}
            </span>
            {set && (
              <span className="project-meta">
                {t('flights', { previous: fmt.date(set.flights.previous), current: fmt.date(set.flights.current) })}
              </span>
            )}
          </div>
        )}
        <div className="header-actions">
          <div className="segmented" role="group" aria-label={t('theme')}>
            {([
              ['light', <Sun key="l" size={14} aria-hidden />, t('themeLight')],
              ['system', <Monitor key="s" size={14} aria-hidden />, t('themeSystem')],
              ['dark', <Moon key="d" size={14} aria-hidden />, t('themeDark')],
            ] as [ThemePref, ReactNode, string][]).map(([value, icon, label]) => (
              <button
                key={value}
                type="button"
                className="icon-toggle"
                aria-pressed={theme === value}
                aria-label={label}
                title={label}
                onClick={() => setTheme(value)}
              >
                {icon}
              </button>
            ))}
          </div>
          <div className="segmented" role="group" aria-label={t('language')}>
            {(['de', 'en'] as Lang[]).map((l) => (
              <button key={l} type="button" aria-pressed={i18n.lang === l} onClick={() => onLang(l)}>
                {l.toUpperCase()}
              </button>
            ))}
          </div>
          <div className="menu" ref={menuRef}>
            <button type="button" className="btn" aria-haspopup="menu" aria-expanded={open} onClick={() => setOpen(!open)}>
              <Upload size={15} aria-hidden /> {t('loadData')} <ChevronDown size={14} aria-hidden />
            </button>
            {open && (
              <div className="menu-list" role="menu">
                {onImport && (
                  <button type="button" role="menuitem" className="menu-item" onClick={() => { setOpen(false); onImport(); }}>
                    <ScanLine size={16} aria-hidden /> {t('importPointClouds')}
                  </button>
                )}
                <button type="button" role="menuitem" className="menu-item" onClick={() => pick(contractInput.current)}>
                  <FileCode2 size={16} aria-hidden /> {t('loadContract')}
                </button>
                <button type="button" role="menuitem" className="menu-item" onClick={() => pick(measurementInput.current)}>
                  <FileSpreadsheet size={16} aria-hidden /> {t('loadMeasurements')}
                </button>
                <button type="button" role="menuitem" className="menu-item" onClick={() => { setOpen(false); onExample(); }}>
                  <Database size={16} aria-hidden /> {t('loadExample')}
                </button>
              </div>
            )}
          </div>
          {onImport && (
            <button type="button" className="btn btn-primary" onClick={onImport}>
              <ScanLine size={15} aria-hidden /> {t('importPointClouds')}
            </button>
          )}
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
          <input
            ref={measurementInput}
            type="file"
            accept=".json,.csv"
            hidden
            onChange={(e) => {
              const f = e.target.files?.[0];
              if (f) onMeasurementFile(f);
              e.target.value = '';
            }}
          />
        </div>
      </div>
    </header>
  );
}
