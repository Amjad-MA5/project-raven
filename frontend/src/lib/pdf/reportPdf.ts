/**
 * Lays out the takeoff documentation (../report.ts) as an A4 landscape PDF for the client's review:
 *
 *   cover   parties, period, amount, key figures and contents
 *   1       summary by item, grouped by the sections of the contract bill
 *   2       the measured road sections along the axis, billed or not
 *   3       quantity takeoff per item: every billed section with method, uncertainty and evidence
 *   4       sections not in this bill, with the reason
 *   5       method and accuracy: flights, alignment, coverage, methods, checks, evidence, data
 *   6       signatures of contractor and client
 *
 * Text is set in Helvetica, which every PDF reader has; its WinAnsi encoding covers German, €, ±,
 * ² and ³. Characters outside it are replaced, so text from any contract file prints.
 */
import { jsPDF } from 'jspdf';
import { autoTable, type CellDef, type CellInput, type RowInput, type Styles, type UserOptions } from 'jspdf-autotable';
import { RAVEN_PATH } from '../../brand.tsx';
import type { Format } from '../../format.ts';
import type { Translator } from '../../i18n.ts';
import { displayDecimals, toMilli } from '../numbers.ts';
import { compressRefs, type ReportModel } from '../report.ts';
import { CONTRACT_TOLERANCE } from '../risks.ts';
import type { ContractBoQ, Measurement, MeasurementSet, Party, Severity, Side } from '../types.ts';

export interface ReportInput {
  boq: ContractBoQ;
  set: MeasurementSet;
  model: ReportModel;
  /** Takeoff number and date, as in the GAEB files of the same takeoff. */
  number: string;
  date: string;
  i18n: Translator;
  fmt: Format;
  /** Deflate the page contents; off in tests, so the text can be searched in the raw file. */
  compress?: boolean;
}

type RGB = [number, number, number];
// The app's light theme.
const INK: RGB = [18, 24, 38];
const INK_2: RGB = [70, 81, 102];
const INK_3: RGB = [95, 107, 128];
const ACCENT: RGB = [29, 90, 122];
const ACCENT_SUBTLE: RGB = [228, 238, 245];
const RULE: RGB = [214, 220, 229];
const TRACK: RGB = [238, 241, 246];
const CRITICAL: RGB = [179, 38, 30];
const CRITICAL_BG: RGB = [252, 235, 234];
const WARNING: RGB = [150, 90, 0];
const OK: RGB = [45, 112, 56];

const PAGE_W = 297;
const PAGE_H = 210;
const MARGIN = 16;
/** Where content starts on pages with the running header. */
const TOP = 23;
const BOTTOM = 17;
const WIDTH = PAGE_W - 2 * MARGIN;
/** Room for content on a page with the running header. */
const PAGE_ROOM = PAGE_H - BOTTOM - TOP;
/** Height of a one-line table row, for keeping short tables on one page. */
const ROW_H = 5.9;

const SEVERITY_COLOR: Record<Severity, RGB> = { critical: CRITICAL, warning: WARNING, info: INK_3 };

/** Characters Helvetica's WinAnsi encoding has beyond Latin-1. */
const WIN_ANSI_EXTRA = new Set('€‚ƒ„…†‡ˆ‰Š‹ŒŽ‘’“”•–—˜™š›œžŸ');
const REPLACE: Record<string, string> = { ' ': ' ', ' ': ' ', ' ': ' ', '−': '-', '≤': '<=', '≥': '>=', '→': '->', '←': '<-', '×': 'x' };

/** Text as Helvetica can print it: odd spaces made plain, anything outside WinAnsi replaced. */
export function printable(text: string): string {
  let out = '';
  for (const ch of text) {
    if (REPLACE[ch] !== undefined) out += REPLACE[ch];
    else {
      const code = ch.codePointAt(0)!;
      out += (code >= 0x20 && code <= 0x7e) || (code >= 0xa0 && code <= 0xff) || WIN_ANSI_EXTRA.has(ch) || ch === '\n' ? ch : '?';
    }
  }
  return out;
}

const RAVEN_POINTS = (RAVEN_PATH.match(/\d+,\d+/g) ?? []).map((p) => p.split(',').map(Number) as [number, number]);

export function writeReportPdf(input: ReportInput): ArrayBuffer {
  const { boq, set, model, i18n, fmt } = input;
  const { t } = i18n;
  const doc = new jsPDF({ orientation: 'landscape', unit: 'mm', format: 'a4', compress: input.compress ?? true });

  const project = set.project.name || boq.projectName;
  const projectNo = set.project.number || boq.projectNumber;
  const number = input.number.trim();
  const takeoff = number ? t('pdf_takeoffNo', { n: number }) : '';
  const dateText = fmt.date(input.date);
  const kicker = [t('pdf_kicker'), takeoff].filter(Boolean).join(' · ');

  doc.setProperties({
    title: printable([kicker, project].join(' – ')),
    subject: printable(`${project} ${projectNo}`.trim()),
    author: printable(boq.contractor?.name ?? ''),
    creator: 'Project Raven',
    keywords: 'Aufmass, Mengenermittlung, GAEB, VOB/B',
  });
  doc.setLanguage(i18n.lang === 'de' ? 'de-DE' : 'en-GB');

  // ---------- Drawing helpers ----------
  const textColor = (c: RGB) => doc.setTextColor(c[0], c[1], c[2]);
  const fillColor = (c: RGB) => doc.setFillColor(c[0], c[1], c[2]);
  const drawColor = (c: RGB) => doc.setDrawColor(c[0], c[1], c[2]);
  const font = (size: number, style: 'normal' | 'bold' = 'normal', color: RGB = INK) => {
    doc.setFont('helvetica', style);
    doc.setFontSize(size);
    textColor(color);
  };
  /** Line height in mm for a font size in points. */
  const lineHeight = (size: number, factor = 1.38) => size * 0.3528 * factor;
  const write = (text: string, x: number, y: number, opts: { align?: 'left' | 'right' | 'center'; charSpace?: number; baseline?: 'top' | 'middle' } = {}) =>
    doc.text(printable(text), x, y, { baseline: opts.baseline ?? 'top', align: opts.align, charSpace: opts.charSpace });
  const wrap = (text: string, width: number): string[] => doc.splitTextToSize(printable(text), width) as string[];
  const fit = (text: string, width: number): string => {
    const clean = printable(text);
    if (doc.getTextWidth(clean) <= width) return clean;
    let s = clean;
    while (s.length > 1 && doc.getTextWidth(`${s}…`) > width) s = s.slice(0, -1);
    return `${s.trimEnd()}…`;
  };

  let y = MARGIN;
  const newPage = () => {
    doc.addPage();
    y = TOP;
  };
  const ensure = (height: number) => {
    if (y + height > PAGE_H - BOTTOM) newPage();
  };
  /** Starts a new page when a block that fits on one page would otherwise be split. */
  const keepTogether = (height: number, minimum = 36) => {
    if (height <= PAGE_ROOM && y + height > PAGE_H - BOTTOM) newPage();
    else ensure(minimum);
  };
  /** A long table may run on to the next page, but never leaves only a few rows on either side. */
  const placeTable = (height: number) => {
    const room = PAGE_H - BOTTOM - y;
    if (height <= room) return;
    const spill = height - room;
    if (room < 60 || (spill < 30 && height <= PAGE_ROOM)) newPage();
  };
  const paragraph = (text: string, opts: { width?: number; size?: number; color?: RGB; x?: number; after?: number } = {}) => {
    const { width = WIDTH, size = 9, color = INK_2, x = MARGIN, after = 3 } = opts;
    font(size, 'normal', color);
    const lh = lineHeight(size);
    for (const line of wrap(text, width)) {
      ensure(lh);
      doc.text(line, x, y, { baseline: 'top' });
      y += lh;
    }
    y += after;
  };
  const subheading = (text: string, x = MARGIN) => {
    ensure(14);
    font(10.5, 'bold', INK);
    write(text, x, y);
    y += 6.5;
  };

  const sectionPages: number[] = [];
  const SECTIONS = [t('pdf_s1'), t('pdf_s2'), t('pdf_s3'), t('pdf_s4'), t('pdf_s5'), t('pdf_s6')];
  const section = (index: number, fresh = true) => {
    if (fresh) newPage();
    sectionPages[index] = doc.getNumberOfPages();
    font(8, 'bold', ACCENT);
    write(String(index + 1).padStart(2, '0'), MARGIN, y, { charSpace: 0.4 });
    font(16, 'bold', INK);
    write(SECTIONS[index], MARGIN, y + 4.2);
    y += 14;
  };

  // ---------- Numbers ----------
  const qty = (n: number, unit: string) => printable(fmt.num(n, displayDecimals(unit) === 0 ? 0 : 3));
  const price = (p: number) => printable(fmt.num(p, toMilli(p) % 10 !== 0 ? 3 : 2));
  const amount = (cents: number) => printable(fmt.num(cents / 100, 2));
  const money = (cents: number) => printable(fmt.money(cents));
  const stations = (from: number, to: number) => `${fmt.station(from)} – ${fmt.station(to)}`;
  const sideText: Record<Side, string> = { L: t('sideL'), R: t('sideR'), B: t('sideB') };
  const address = (p: Party | undefined) =>
    p ? [p.name, p.street, [p.postcode, p.city].filter(Boolean).join(' ')].filter((l): l is string => !!l?.trim()) : ['–'];

  // ---------- Tables ----------
  const right = (content: string, styles: Partial<Styles> = {}): CellDef => ({ content, styles: { halign: 'right', ...styles } });
  const table = (opts: UserOptions) => {
    autoTable(doc, {
      theme: 'plain',
      startY: y,
      margin: { left: MARGIN, right: MARGIN, top: TOP, bottom: BOTTOM },
      showHead: 'everyPage',
      showFoot: 'lastPage',
      rowPageBreak: 'avoid',
      styles: {
        font: 'helvetica',
        fontSize: 7.8,
        textColor: INK,
        cellPadding: { top: 1.35, bottom: 1.35, left: 1.6, right: 1.6 },
        overflow: 'linebreak',
        valign: 'top',
        lineColor: RULE,
      },
      headStyles: { fontStyle: 'bold', fontSize: 7, textColor: INK_3, lineWidth: { bottom: 0.35 }, lineColor: INK_3, valign: 'bottom' },
      bodyStyles: { lineWidth: { bottom: 0.1 } },
      footStyles: { fontStyle: 'bold', lineWidth: { top: 0.35 }, lineColor: INK },
      ...opts,
    });
    y = (doc as unknown as { lastAutoTable: { finalY: number } }).lastAutoTable.finalY + 4;
  };

  // ---------- Cover ----------
  font(8.5, 'bold', ACCENT);
  write(kicker.toUpperCase(), MARGIN, y, { charSpace: 0.5 });
  y += 7;
  const coverTextW = 168;
  font(24, 'bold', INK);
  for (const line of wrap(project, coverTextW)) {
    doc.text(line, MARGIN, y, { baseline: 'top' });
    y += lineHeight(24, 1.15);
  }
  y += 1.5;
  font(11, 'normal', INK_2);
  write([projectNo ? t('pdf_project', { number: projectNo }) : '', boq.boqLabel].filter(Boolean).join(' · '), MARGIN, y);
  y += 9;
  paragraph(t('pdf_lead', { previous: fmt.date(set.flights.previous), current: fmt.date(set.flights.current) }), {
    width: coverTextW,
    size: 9.5,
  });
  const leadEnd = y;

  // The amount, on the basis the bill uses.
  const boxW = 84;
  const boxX = PAGE_W - MARGIN - boxW;
  let by = MARGIN;
  const boxH = model.basis === 'cumulative' ? 52 : 41;
  fillColor(ACCENT_SUBTLE);
  doc.roundedRect(boxX, by, boxW, boxH, 2, 2, 'F');
  by += 6;
  font(7.5, 'bold', ACCENT);
  write(t('pdf_amount').toUpperCase(), boxX + 6, by, { charSpace: 0.3 });
  by += 4.5;
  font(7.5, 'normal', INK_3);
  write(t(model.basis === 'cumulative' ? 'basisCumulative' : 'basisPeriod'), boxX + 6, by);
  by += 7;
  const boxRow = (label: string, value: string, size: number, style: 'normal' | 'bold', color: RGB) => {
    font(size, style, color);
    write(label, boxX + 6, by);
    write(value, boxX + boxW - 6, by, { align: 'right' });
  };
  boxRow(t('net'), money(model.netCents), 9.5, 'normal', INK);
  by += 5.5;
  boxRow(t('vat', { pct: fmt.num(boq.vatPercent, 0) }), money(model.vatCents), 9.5, 'normal', INK);
  by += 6.5;
  drawColor(ACCENT);
  doc.setLineWidth(0.3);
  doc.line(boxX + 6, by - 2, boxX + boxW - 6, by - 2);
  boxRow(t('gross'), money(model.netCents + model.vatCents), 14, 'bold', INK);
  by += 9;
  if (model.basis === 'cumulative') {
    boxRow(t('pdf_ofWhichPrevious'), money(model.previousCents), 7.5, 'normal', INK_2);
    by += 4.5;
    boxRow(t('pdf_ofWhichPeriod'), money(model.cumulativeCents - model.previousCents), 7.5, 'bold', INK_2);
  }

  // Parties, period and basis in four columns.
  y = Math.max(leadEnd, MARGIN + boxH) + 6;
  const colGap = 8;
  const colW = (WIDTH - 3 * colGap) / 4;
  const infoTop = y;
  let infoBottom = y;
  const infoBlock = (col: number, blocks: [string, string[]][]) => {
    let iy = infoTop;
    const x = MARGIN + col * (colW + colGap);
    for (const [label, lines] of blocks) {
      font(7, 'bold', INK_3);
      write(label.toUpperCase(), x, iy, { charSpace: 0.3 });
      iy += 4.2;
      font(9, 'normal', INK);
      for (const line of lines.flatMap((l) => wrap(l, colW))) {
        doc.text(line, x, iy, { baseline: 'top' });
        iy += lineHeight(9);
      }
      iy += 3.5;
    }
    infoBottom = Math.max(infoBottom, iy);
  };
  infoBlock(0, [[t('pdf_owner'), address(boq.owner)]]);
  infoBlock(1, [[t('pdf_contractor'), address(boq.contractor)]]);
  infoBlock(2, [
    [t('pdf_period'), [`${fmt.date(set.flights.previous)} – ${fmt.date(set.flights.current)}`]],
    [t('pdf_takeoffDate'), [dateText]],
  ]);
  infoBlock(3, [
    [t('pdf_contract'), [[boq.boqLabel, boq.boqName !== boq.boqLabel ? `(${boq.boqName})` : ''].filter(Boolean).join(' ')]],
    [t('pdf_basis'), [t(model.basis === 'cumulative' ? 'basisCumulative' : 'basisPeriod')]],
  ]);
  y = infoBottom + 1;
  drawColor(RULE);
  doc.setLineWidth(0.2);
  doc.line(MARGIN, y, PAGE_W - MARGIN, y);
  y += 6;

  // Key figures.
  font(7, 'bold', INK_3);
  write(t('pdf_keyFigures').toUpperCase(), MARGIN, y, { charSpace: 0.3 });
  y += 5;
  const q = set.quality ?? {};
  const tiles: [string, string, RGB][] = [
    [String(model.items.length), t('pdf_tileItems'), INK],
    [`${model.rowsBilled} / ${model.rowsMeasured}`, t('pdf_tileSections'), INK],
    [String(model.leftOut.length), t('pdf_tileLeftOut'), model.leftOut.length ? WARNING : INK],
  ];
  if (q.alignmentOffsetM !== undefined && q.alignmentNoiseM !== undefined) {
    tiles.push([`${fmt.num(Math.abs(q.alignmentOffsetM) * 100, 1)} / ${fmt.num(q.alignmentNoiseM * 100, 1)} cm`, t('pdf_tileAlignment'), INK]);
  }
  if (q.coveragePct !== undefined) tiles.push([`${fmt.num(q.coveragePct, 1)} %`, t('pdf_tileCoverage'), INK]);
  const tileW = (WIDTH - (tiles.length - 1) * 6) / tiles.length;
  const tileH = 21;
  tiles.forEach(([value, label, color], i) => {
    const x = MARGIN + i * (tileW + 6);
    drawColor(RULE);
    doc.setLineWidth(0.2);
    doc.roundedRect(x, y, tileW, tileH, 1.5, 1.5, 'S');
    font(15, 'bold', color);
    write(value, x + 4, y + 3.5);
    font(7.5, 'normal', INK_2);
    const lines = wrap(label, tileW - 8);
    lines.slice(0, 2).forEach((line, k) => {
      doc.text(k === 1 && lines.length > 2 ? fit(`${line} ${lines.slice(2).join(' ')}`, tileW - 8) : line, x + 4, y + 11.6 + k * 3.4, { baseline: 'top' });
    });
  });
  y += tileH + 9;
  const contentsY = y; // the contents are written last, once the page numbers are known

  // ---------- 1 Summary by item ----------
  section(0);
  const amountHead = model.basis === 'cumulative' ? t('pdf_colAmountTotal') : t('colAmount');
  const summaryBody: RowInput[] = [];
  const showGroups = model.groups.length > 1 || model.groups.some((g) => g.number || g.label);
  for (const g of model.groups) {
    if (showGroups) {
      summaryBody.push([{ content: printable(`${g.number}  ${g.label}`.trim()), colSpan: 11, styles: { fontStyle: 'bold', textColor: ACCENT, fillColor: ACCENT_SUBTLE } }]);
    }
    for (const r of g.items) {
      const s = r.summary;
      const over = s.shareOfContract !== null && s.shareOfContract > 1 + CONTRACT_TOLERANCE;
      summaryBody.push([
        { content: r.item.oz, styles: { fontStyle: 'bold' } },
        printable(r.item.shortText),
        printable(r.item.unit),
        right(price(r.item.unitPrice)),
        right(qty(r.item.qty, r.item.unit)),
        right(qty(s.previous, s.unit)),
        right(qty(s.period, s.unit)),
        right(qty(s.cumulative, s.unit), { fontStyle: 'bold' }),
        right(qty(s.uncertainty, s.unit), { textColor: INK_3 }),
        right(s.shareOfContract === null ? '–' : printable(fmt.percent(s.shareOfContract)), over ? { textColor: WARNING, fontStyle: 'bold' } : {}),
        right(amount(r.amountCents)),
      ]);
    }
    if (model.groups.length > 1) {
      const subtotal = g.items.reduce((sum, r) => sum + r.amountCents, 0);
      summaryBody.push([
        { content: printable(`${t('pdf_sum')} ${g.number} ${g.label}`.trim()), colSpan: 10, styles: { halign: 'right', textColor: INK_2 } },
        right(amount(subtotal), { fontStyle: 'bold' }),
      ]);
    }
  }
  table({
    head: [[
      t('colOz'), t('colText'), t('colUnit'), right(t('pdf_colUnitPrice')), right(t('colContract')), right(t('colPrevious')),
      right(t('colPeriod')), right(t('colTotal')), right('±'), right(t('colShare')), right(amountHead),
    ]],
    body: summaryBody,
    foot: [[{ content: t('pdf_sum'), colSpan: 10, styles: { halign: 'right' } }, right(amount(model.netCents))]],
    columnStyles: {
      0: { cellWidth: 17 }, 2: { cellWidth: 13 }, 3: { cellWidth: 17 }, 4: { cellWidth: 23 }, 5: { cellWidth: 23 },
      6: { cellWidth: 23 }, 7: { cellWidth: 24 }, 8: { cellWidth: 18 }, 9: { cellWidth: 16 }, 10: { cellWidth: 25 },
    },
  });
  paragraph(t('pdf_s1Note', { cur: boq.currency }), { size: 7.8, color: INK_3 });

  // ---------- 2 Sections along the road ----------
  section(1);
  paragraph(t('pdf_s2Lead'), { size: 8.5 });
  const legend = (x: number, label: string, billed: boolean) => {
    if (billed) {
      fillColor(ACCENT);
      doc.rect(x, y + 0.4, 6, 3, 'F');
    } else {
      fillColor(CRITICAL_BG);
      drawColor(CRITICAL);
      doc.setLineWidth(0.25);
      doc.rect(x, y + 0.4, 6, 3, 'FD');
    }
    font(7.8, 'normal', INK_2);
    write(label, x + 8, y);
    return x + 8 + doc.getTextWidth(printable(label)) + 8;
  };
  legend(legend(MARGIN, t('pdf_legendBilled'), true), t('pdf_legendNotBilled'), false);
  y += 9;
  {
    const labelW = 76;
    const x0 = MARGIN + labelW;
    const x1 = PAGE_W - MARGIN;
    const { from, to } = model.stations;
    const span = Math.max(to - from, 1);
    const xAt = (st: number) => x0 + ((st - from) / span) * (x1 - x0);
    const step = [50, 100, 200, 250, 500, 1000, 2000, 5000, 10000].find((s) => span / s <= 10) ?? 20000;
    const ticks: number[] = [];
    for (let st = Math.ceil(from / step) * step; st <= to + 1e-6; st += step) ticks.push(st);
    const rowH = 8.5;
    const barH = 5;
    let i = 0;
    while (i < model.overview.length) {
      const perPage = Math.max(1, Math.floor((PAGE_H - BOTTOM - y - 8) / rowH));
      const lines = model.overview.slice(i, i + perPage);
      font(7, 'normal', INK_3);
      write(t('colStation'), MARGIN, y);
      for (const st of ticks) write(fmt.station(st), xAt(st), y, { align: 'center' });
      const top = y + 5;
      const bottom = top + lines.length * rowH;
      drawColor(RULE);
      doc.setLineWidth(0.12);
      for (const st of ticks) doc.line(xAt(st), top - 1, xAt(st), bottom);
      lines.forEach((line, k) => {
        const barTop = top + k * rowH + (rowH - barH) / 2;
        font(7.5, 'bold', line.item ? INK : CRITICAL);
        write(line.oz, MARGIN, barTop + barH / 2, { baseline: 'middle' });
        font(7.5, 'normal', INK_2);
        write(fit(line.item?.shortText ?? t('pdf_notInContractShort'), labelW - 22), MARGIN + 17, barTop + barH / 2, { baseline: 'middle' });
        fillColor(TRACK);
        doc.rect(x0, barTop, x1 - x0, barH, 'F');
        for (const { measurement: m, billed } of line.sections) {
          const xa = xAt(Math.max(m.stationFrom, from));
          const w = Math.max(0.5, xAt(Math.min(m.stationTo, to)) - xa - 0.35);
          const h = m.side === 'B' ? barH : barH / 2 - 0.2;
          const top2 = m.side === 'R' ? barTop + barH / 2 + 0.2 : barTop;
          if (billed) {
            fillColor(ACCENT);
            doc.rect(xa, top2, w, h, 'F');
          } else {
            fillColor(CRITICAL_BG);
            drawColor(CRITICAL);
            doc.setLineWidth(0.25);
            doc.rect(xa, top2, w, h, 'FD');
          }
        }
      });
      y = bottom + 5;
      i += lines.length;
      if (i < model.overview.length) newPage();
    }
  }

  // ---------- 3 Quantity takeoff by item ----------
  section(2);
  paragraph(t('pdf_s3Lead'), { size: 8.5, after: 5 });
  for (const r of model.items) {
    const s = r.summary;
    // One method for the whole item goes above the table; otherwise each row names its own.
    const methods = [...new Set(r.rows.map((m) => m.method.trim()))];
    const oneMethod = methods.length === 1;
    const meta = [
      t('pdf_itemMeta', { unit: r.item.unit, price: `${price(r.item.unitPrice)} ${boq.currency}`, qty: qty(r.item.qty, r.item.unit) }),
      oneMethod && methods[0] ? `${t('colMethod')}: ${methods[0]}` : '',
    ].filter(Boolean).join(' · ');
    placeTable(10.5 + (r.rows.length + 2) * ROW_H + 4);
    font(10, 'bold', ACCENT);
    write(r.item.oz, MARGIN, y);
    font(10, 'bold', INK);
    write(fit(r.item.shortText, WIDTH - 22), MARGIN + 20, y);
    y += 5.2;
    font(7.8, 'normal', INK_3);
    write(fit(meta, WIDTH - 20), MARGIN + 20, y);
    y += 5.3;
    const cols: { head: CellInput; cell: (m: Measurement, k: number) => CellInput; foot: CellInput; width?: number }[] = [
      { head: right(t('pdf_colNo')), cell: (_m, k) => right(String(k + 1), { textColor: INK_3 }), foot: '', width: 10 },
      { head: t('colStation'), cell: (m) => stations(m.stationFrom, m.stationTo), foot: t('pdf_sum'), width: 30 },
      { head: t('colSide'), cell: (m) => sideText[m.side], foot: '', width: 22 },
      { head: right(t('colPrevious')), cell: (m) => right(qty(m.qtyPrevious, s.unit)), foot: right(qty(s.previous, s.unit)), width: 27 },
      { head: right(t('colTotal')), cell: (m) => right(qty(m.qtyCumulative, s.unit), { fontStyle: 'bold' }), foot: right(qty(s.cumulative, s.unit)), width: 27 },
      { head: right(t('colPeriod')), cell: (m) => right(qty(m.qtyCumulative - m.qtyPrevious, s.unit)), foot: right(qty(s.period, s.unit)), width: 27 },
      { head: right('±'), cell: (m) => right(qty(m.uncertainty, s.unit), { textColor: INK_3 }), foot: right(qty(s.uncertainty, s.unit)), width: 21 },
      ...(oneMethod ? [] : [{ head: t('colMethod'), cell: (m: Measurement) => printable(m.method || '–'), foot: '' }]),
      {
        head: t('colEvidence'),
        cell: (m) => (m.evidenceRef ? printable(m.evidenceRef) : { content: '–', styles: { textColor: WARNING } }),
        foot: '',
        width: 22,
      },
      { head: t('pdf_colNote'), cell: (m) => printable(m.note ?? ''), foot: '' },
    ];
    table({
      head: [cols.map((c) => c.head)],
      body: r.rows.map((m, k) => cols.map((c) => c.cell(m, k))),
      foot: [cols.map((c) => c.foot)],
      columnStyles: Object.fromEntries(cols.flatMap((c, i) => (c.width ? [[i, { cellWidth: c.width }]] : []))),
    });
    y += 4;
  }

  // ---------- 4 Not in this bill ----------
  section(3);
  if (!model.leftOut.length) {
    paragraph(t('pdf_s4None'));
  } else {
    paragraph(t('pdf_s4Lead'), { size: 8.5, after: 4 });
    table({
      head: [[t('colOz'), t('colText'), t('colStation'), t('colSide'), right(t('colTotal')), t('colUnit'), t('pdf_colReason'), t('pdf_colNote')]],
      body: model.leftOut.map(({ measurement: m, item, reasons }) => [
        { content: m.oz, styles: { fontStyle: 'bold' } },
        printable(item?.shortText ?? t('pdf_notInContractShort')),
        stations(m.stationFrom, m.stationTo),
        sideText[m.side],
        right(qty(m.qtyCumulative, m.unit)),
        printable(m.unit),
        reasons.length
          ? {
              content: printable(reasons.map((r) => i18n.risk(r.code).title).join('; ')),
              styles: { textColor: SEVERITY_COLOR[reasons.some((r) => r.severity === 'critical') ? 'critical' : 'warning'] },
            }
          : { content: t('pdf_reasonManual'), styles: { textColor: INK_2 } },
        printable(m.note ?? ''),
      ]),
      columnStyles: { 0: { cellWidth: 17 }, 2: { cellWidth: 30 }, 3: { cellWidth: 20 }, 4: { cellWidth: 25 }, 5: { cellWidth: 14 }, 6: { cellWidth: 52 }, 7: { cellWidth: 52 } },
    });
  }

  // ---------- 5 Method and accuracy ----------
  // How it was measured on the left; methods, evidence and data on the right; the checks below, full width.
  section(4);
  const leftW = 150;
  const rightX = MARGIN + leftW + 12;
  const rightW = PAGE_W - MARGIN - rightX;
  const twoColumns = y + 6.5 + (model.methods.length + 1) * ROW_H + 70 <= PAGE_H - BOTTOM;
  const sideX = twoColumns ? rightX : MARGIN;
  const sideW = twoColumns ? rightW : 190;
  const top = y;
  paragraph(t('pdf_s5Flights', { previous: fmt.date(set.flights.previous), current: fmt.date(set.flights.current) }), { width: leftW });
  if (q.alignmentOffsetM !== undefined && q.alignmentNoiseM !== undefined) {
    paragraph(t('pdf_s5Alignment', { offset: fmt.num(Math.abs(q.alignmentOffsetM) * 100, 1), noise: fmt.num(q.alignmentNoiseM * 100, 1) }), { width: leftW });
  }
  if (q.coveragePct !== undefined) paragraph(t('pdf_s5Coverage', { pct: fmt.num(q.coveragePct, 1) }), { width: leftW });
  paragraph(t('pdf_s5Uncertainty'), { width: leftW, after: 5 });
  const leftEnd = y;

  if (twoColumns) y = top;
  subheading(t('pdf_methodsTitle'), sideX);
  table({
    margin: { left: sideX, right: PAGE_W - sideX - sideW, top: TOP, bottom: BOTTOM },
    head: [[t('colMethod'), right(t('pdf_colItems')), right(t('pdf_colSections'))]],
    body: model.methods.map((m) => [printable(m.method || '–'), right(String(m.items)), right(String(m.sections))]),
    columnStyles: { 1: { cellWidth: 20 }, 2: { cellWidth: 22 } },
  });
  y += 2;
  subheading(t('pdf_evidenceTitle'), sideX);
  paragraph(model.evidence.length ? t('pdf_evidenceText', { refs: compressRefs(model.evidence) }) : t('pdf_evidenceNone'), { x: sideX, width: sideW, after: 4 });
  subheading(t('pdf_sourcesTitle'), sideX);
  paragraph(t('pdf_sourceContract', { file: boq.source }), { x: sideX, width: sideW, after: 0.5 });
  paragraph(t('pdf_sourceMeasurements', { file: set.source }), { x: sideX, width: sideW, after: 0.5 });
  paragraph(t('pdf_sourceSoftware', { date: fmt.date(isoToday()) }), { x: sideX, width: sideW, after: 4 });
  if (twoColumns) y = Math.max(y, leftEnd);
  y += 2;

  // Two checks per row, so the list stays on one page.
  const half = Math.ceil(model.checks.length / 2);
  keepTogether(14 + 12 + (half + 1) * ROW_H, 40);
  subheading(t('pdf_checksTitle'));
  paragraph(t('pdf_checksLead'), { width: 190, size: 8.5 });
  const checkCells = (c: (typeof model.checks)[number] | undefined): CellInput[] =>
    !c
      ? ['', '']
      : [
          printable(i18n.risk(c.code).title),
          c.count
            ? { content: t('pdf_checkFound', { n: c.count, severity: i18n.severity(c.severity) }), styles: { textColor: SEVERITY_COLOR[c.severity], fontStyle: 'bold' } }
            : { content: t('pdf_checkPassed'), styles: { textColor: OK } },
        ];
  const gap: CellDef = { content: '', styles: { lineWidth: 0 } };
  table({
    head: [[t('pdf_colCheck'), t('pdf_colResult'), gap, t('pdf_colCheck'), t('pdf_colResult')]],
    body: model.checks.slice(0, half).map((c, i) => [...checkCells(c), gap, ...checkCells(model.checks[half + i])]),
    columnStyles: { 1: { cellWidth: 34 }, 2: { cellWidth: 10 }, 4: { cellWidth: 34 } },
  });
  y += 3;

  // ---------- 6 Signatures ----------
  const signH = 52;
  if (y + 4 + 14 + 10 + signH > PAGE_H - BOTTOM) newPage();
  else y += 4;
  section(5, false);
  paragraph(t('pdf_s6Lead'), { size: 8.5, after: 5 });
  const signW = (WIDTH - 10) / 2;
  const signBox = (x: number, title: string, withChecks: boolean) => {
    drawColor(RULE);
    doc.setLineWidth(0.25);
    doc.roundedRect(x, y, signW, signH, 1.5, 1.5, 'S');
    font(9, 'bold', INK);
    write(title, x + 6, y + 5);
    if (withChecks) {
      [t('pdf_acceptedAsIs'), t('pdf_acceptedWithChanges')].forEach((label, k) => {
        const cy = y + 12 + k * 5.5;
        drawColor(INK_3);
        doc.setLineWidth(0.25);
        doc.rect(x + 6, cy, 3, 3, 'S');
        font(8, 'normal', INK_2);
        write(label, x + 11.5, cy - 0.1);
      });
    }
    const lines: [number, string][] = [[y + 33, t('pdf_signPlaceDate')], [y + 46, t('pdf_signName')]];
    for (const [ly, label] of lines) {
      drawColor(INK_3);
      doc.setLineWidth(0.2);
      doc.line(x + 6, ly, x + signW - 6, ly);
      font(7, 'normal', INK_3);
      write(label, x + 6, ly + 1.2);
    }
  };
  signBox(MARGIN, t('pdf_signContractor'), false);
  signBox(MARGIN + signW + 10, t('pdf_signOwner'), true);
  y += signH;

  // ---------- Contents, now that the page numbers are known ----------
  doc.setPage(1);
  y = contentsY;
  font(7, 'bold', INK_3);
  write(t('pdf_contents').toUpperCase(), MARGIN, y, { charSpace: 0.3 });
  y += 5.5;
  const contentsW = 150;
  SECTIONS.forEach((title, i) => {
    font(9, 'bold', ACCENT);
    write(String(i + 1).padStart(2, '0'), MARGIN, y);
    font(9, 'normal', INK);
    write(title, MARGIN + 9, y);
    const page = String(sectionPages[i] ?? '');
    write(page, MARGIN + contentsW, y, { align: 'right' });
    const from = MARGIN + 11 + doc.getTextWidth(printable(title));
    const to = MARGIN + contentsW - doc.getTextWidth(page) - 2;
    drawColor(RULE);
    doc.setLineWidth(0.2);
    doc.setLineDashPattern([0.4, 1], 0);
    if (to > from) doc.line(from, y + 2.6, to, y + 2.6);
    doc.setLineDashPattern([], 0);
    y += 5.6;
  });

  // ---------- Running header and footer on every page ----------
  const total = doc.getNumberOfPages();
  const footerLeft = [project, projectNo, takeoff, dateText].filter(Boolean).join(' · ');
  for (let p = 1; p <= total; p++) {
    doc.setPage(p);
    if (p > 1) {
      font(7.2, 'bold', INK_3);
      write(kicker.toUpperCase(), MARGIN, 10, { charSpace: 0.3 });
      font(7.2, 'normal', INK_3);
      write(fit(project, 120), PAGE_W - MARGIN, 10, { align: 'right' });
      drawColor(RULE);
      doc.setLineWidth(0.2);
      doc.line(MARGIN, 14.5, PAGE_W - MARGIN, 14.5);
    }
    const fy = PAGE_H - 9.5;
    drawColor(RULE);
    doc.setLineWidth(0.2);
    doc.line(MARGIN, fy - 3, PAGE_W - MARGIN, fy - 3);
    font(7, 'normal', INK_3);
    write(fit(footerLeft, 120), MARGIN, fy);
    write(t('pdf_page', { n: p, total }), PAGE_W - MARGIN, fy, { align: 'right' });
    const made = t('pdf_madeWith');
    const markW = 5.4;
    const madeW = markW + 1.6 + doc.getTextWidth(printable(made));
    const mx = PAGE_W / 2 - madeW / 2;
    drawMark(doc, mx, fy - 0.2, markW, ACCENT);
    write(made, mx + markW + 1.6, fy);
  }

  return doc.output('arraybuffer');
}

function isoToday(): string {
  const d = new Date();
  return `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, '0')}-${String(d.getDate()).padStart(2, '0')}`;
}

/** Project Raven's mark, as a filled polygon, `width` mm wide with its top at `y`. */
function drawMark(doc: jsPDF, x: number, y: number, width: number, color: RGB) {
  if (RAVEN_POINTS.length < 3) return;
  const scale = width / 1000;
  const [first, ...rest] = RAVEN_POINTS;
  const segments = rest.map((p, i) => {
    const prev = i === 0 ? first : rest[i - 1];
    return [p[0] - prev[0], p[1] - prev[1]];
  });
  doc.setFillColor(color[0], color[1], color[2]);
  doc.lines(segments, x + first[0] * scale, y + first[1] * scale, [scale, scale], 'F', true);
}
