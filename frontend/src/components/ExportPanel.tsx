import { Check, Copy, Download, Eye, Info, TriangleAlert, X } from 'lucide-react';
import { useEffect, useMemo, useRef, useState } from 'react';
import type { Format } from '../format.ts';
import { useI18n } from '../i18n.ts';
import type { BillingSummary } from '../lib/billing.ts';
import { periodQty } from '../lib/billing.ts';
import {
  exportFileName, exportItems, missingAddressFields, writeCsv, writeX31, writeX89,
  type ExportFormat, type ExportOptions, type GaebVersion, type QuantityBasis,
} from '../lib/gaeb/exports.ts';
import { toMilli } from '../lib/numbers.ts';
import type { ContractBoQ, Measurement, MeasurementSet } from '../lib/types.ts';

const FORMAT_TEXT = {
  X31: ['fmtX31', 'fmtX31Desc'],
  X89: ['fmtX89', 'fmtX89Desc'],
  CSV: ['fmtCSV', 'fmtCSVDesc'],
} as const;

interface Props {
  contract: ContractBoQ;
  set: MeasurementSet;
  summary: BillingSummary;
  fmt: Format;
}

const today = () => {
  const d = new Date();
  return `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, '0')}-${String(d.getDate()).padStart(2, '0')}`;
};

export function ExportPanel({ contract, set, summary, fmt }: Props) {
  const { t } = useI18n();
  const [format, setFormat] = useState<ExportFormat>('X31');
  const [version, setVersion] = useState<GaebVersion>('3.3');
  const [basis, setBasis] = useState<QuantityBasis>('cumulative');
  const [number, setNumber] = useState('1');
  const [date, setDate] = useState(today());
  const [copied, setCopied] = useState<'ok' | 'failed' | null>(null);
  const [previewOpen, setPreviewOpen] = useState(false);
  const dialog = useRef<HTMLDialogElement>(null);

  // Client and contractor come from the contract file.
  const opts: ExportOptions = { format, version, basis, number, date };
  const isGaeb = format !== 'CSV';

  const result = useMemo(() => {
    if (format === 'X31') return { content: writeX31(contract, set, summary, opts), net: null, vat: null };
    if (format === 'X89') {
      const r = writeX89(contract, set, summary, opts);
      return { content: r.xml, net: r.netCents, vat: r.vatCents };
    }
    return { content: writeCsv(summary), net: null, vat: null };
  }, [contract, set, summary, format, version, basis, number, date]);

  const fileName = exportFileName(contract, set, opts);
  const items = exportItems(summary, basis);
  const qtyOf = (m: Measurement) => (basis === 'cumulative' ? m.qtyCumulative : periodQty(m));
  const rows = items.reduce((n, s) => n + s.included.filter((m) => toMilli(qtyOf(m)) !== 0).length, 0);
  const nothing = isGaeb && items.length === 0;
  const text = result.content.replace(/^﻿/, '');
  const lineCount = text.split(/\r?\n/).length;

  // GAEB needs a full address for both parties; say so only when the contract file lacks one.
  const incomplete = [
    ...(missingAddressFields(contract.owner).length ? [t('owner')] : []),
    ...(missingAddressFields(contract.contractor).length ? [t('contractor')] : []),
  ];

  useEffect(() => {
    const d = dialog.current;
    if (!d) return;
    if (previewOpen && !d.open) d.showModal();
    if (!previewOpen && d.open) d.close();
  }, [previewOpen]);

  const download = () => {
    const type = format === 'CSV' ? 'text/csv;charset=utf-8' : 'application/xml';
    const url = URL.createObjectURL(new Blob([result.content], { type }));
    const a = document.createElement('a');
    a.href = url;
    a.download = fileName;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  };

  const copy = async () => {
    try {
      await navigator.clipboard.writeText(text);
      setCopied('ok');
    } catch {
      setCopied('failed');
    }
    setTimeout(() => setCopied(null), 2500);
  };

  return (
    <div className="export">
      <div className="stack">
        <section className="card">
          <h3>{t('exportFormat')}</h3>
          <div className="formats" role="radiogroup">
            {(['X31', 'X89', 'CSV'] as ExportFormat[]).map((f) => (
              <label key={f} className="format">
                <input type="radio" name="format" id={`format-${f}`} checked={format === f} onChange={() => setFormat(f)} />
                <span className="format-name">{t(FORMAT_TEXT[f][0])}</span>
                <span className="format-desc">{t(FORMAT_TEXT[f][1])}</span>
              </label>
            ))}
          </div>
        </section>
        <section className="card">
          <div className="fields">
            <label className="field">
              <span>{t('version')}</span>
              <select id="gaeb-version" value={version} disabled={!isGaeb} onChange={(e) => setVersion(e.target.value as GaebVersion)}>
                <option value="3.3">{t('version33')}</option>
                <option value="3.2">{t('version32')}</option>
              </select>
            </label>
            <label className="field">
              <span>{t('basis')}</span>
              <select id="basis" value={basis} disabled={!isGaeb} onChange={(e) => setBasis(e.target.value as QuantityBasis)}>
                <option value="cumulative">{t('basisCumulative')}</option>
                <option value="period">{t('basisPeriod')}</option>
              </select>
            </label>
            <label className="field">
              <span>{t('number')}</span>
              <input id="export-number" value={number} maxLength={12} onChange={(e) => setNumber(e.target.value)} />
            </label>
            <label className="field">
              <span>{t('date')}</span>
              <input id="export-date" type="date" value={date} onChange={(e) => setDate(e.target.value || today())} />
            </label>
          </div>
        </section>
      </div>

      <section className="card stack">
        <h3 style={{ marginBottom: 0 }}>{t('summary')}</h3>
        <div className="file-name">{fileName}</div>
        <ul className="summary-lines">
          {isGaeb && <li>{t('summaryItems', { items: items.length, rows })}</li>}
          {summary.totals.rowsExcluded > 0 && <li>{t('summaryLeftOut', { n: summary.totals.rowsExcluded })}</li>}
          {isGaeb && summary.unmatched.length > 0 && <li>{t('summaryNotExported', { n: summary.unmatched.length })}</li>}
        </ul>
        {result.net !== null && result.vat !== null && (
          <dl className="totals">
            <dt>{t('net')}</dt>
            <dd>{fmt.money(result.net)}</dd>
            <dt>{t('vat', { pct: fmt.num(contract.vatPercent, 0) })}</dt>
            <dd>{fmt.money(result.vat)}</dd>
            <dt className="grand">{t('gross')}</dt>
            <dd className="grand">{fmt.money(result.net + result.vat)}</dd>
          </dl>
        )}
        {isGaeb && (
          <div className="notice notice-info">
            <Info size={15} aria-hidden />
            <p>{t(format === 'X31' ? 'noteX31' : 'noteX89')}</p>
          </div>
        )}
        {isGaeb && incomplete.length > 0 && (
          <div className="notice notice-warning">
            <TriangleAlert size={15} aria-hidden />
            <p>{t('addressIncomplete', { parties: incomplete.join(', ') })}</p>
          </div>
        )}
        {nothing && (
          <div className="notice notice-warning">
            <TriangleAlert size={15} aria-hidden />
            <p>{t('nothingToExport')}</p>
          </div>
        )}
        <div className="actions">
          <button type="button" className="btn btn-primary" onClick={download} disabled={nothing}>
            <Download size={15} aria-hidden /> {t('download')}
          </button>
          <button type="button" className="btn" onClick={() => setPreviewOpen(true)} disabled={nothing}>
            <Eye size={15} aria-hidden /> {t('previewFile')}
          </button>
        </div>
      </section>

      <dialog
        ref={dialog}
        className="modal"
        aria-labelledby="preview-title"
        onClose={() => setPreviewOpen(false)}
        onClick={(e) => {
          if (e.target === e.currentTarget) setPreviewOpen(false); // a click on the backdrop
        }}
      >
        <header className="modal-head">
          <div className="modal-title">
            <h2 id="preview-title">{t('preview')}</h2>
            <span className="file-name">{fileName} · {t('previewLines', { n: lineCount })}</span>
          </div>
          <button type="button" className="btn" onClick={copy}>
            <span key={copied === 'ok' ? 'done' : 'idle'} className={copied === 'ok' ? 'swap' : 'swap-idle'}>
              {copied === 'ok' ? <Check size={15} aria-hidden /> : <Copy size={15} aria-hidden />}
              {copied === 'ok' ? t('copied') : t('copy')}
            </span>
          </button>
          <button type="button" className="btn icon-btn" onClick={() => setPreviewOpen(false)} aria-label={t('close')}>
            <X size={16} aria-hidden />
          </button>
        </header>
        {copied === 'failed' && <p className="modal-note muted">{t('copyFailed')}</p>}
        {previewOpen && <pre className="preview" tabIndex={0}>{text}</pre>}
      </dialog>
    </div>
  );
}
