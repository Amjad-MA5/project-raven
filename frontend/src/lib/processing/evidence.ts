/**
 * The service's evidence (GET /jobs/<id>/evidence) grouped the way the bill is: per contract item and road
 * section, with the previous and the current flight's count. Only boxes marked `counted` count; the others
 * (too far from the axis) are listed with their section. A minimum score hides boxes for viewing only.
 */
import type { EvidenceBox, EvidenceItem, JobEvidence } from './api.ts';

export interface EvidenceRow {
  flight: EvidenceItem['flight'];
  date: string;
  box: EvidenceBox;
}

export interface EvidenceSection {
  oz: string;
  /** Section bounds in metres along the axis; null without an axis (the whole site). */
  from: number | null;
  to: number | null;
  previous: number;
  current: number;
  boxes: EvidenceRow[];
}

export function evidenceSections(evidence: JobEvidence, minScore = 0): EvidenceSection[] {
  const length = evidence.axis ? evidence.section_length_m : null;
  const end = evidence.axis_length_m;
  const last = length && end ? Math.max(0, Math.ceil(end / length) - 1) : Infinity;
  const sections = new Map<string, EvidenceSection>();
  for (const item of evidence.items) {
    for (const box of item.boxes) {
      if (box.score < minScore) continue;
      let from: number | null = null;
      let to: number | null = null;
      if (length && box.station !== null) {
        const k = Math.min(Math.floor(box.station / length), last);
        from = k * length;
        to = end ? Math.min((k + 1) * length, end) : (k + 1) * length;
      }
      const key = `${item.oz}\u0000${from ?? ''}`;
      let s = sections.get(key);
      if (!s) sections.set(key, (s = { oz: item.oz, from, to, previous: 0, current: 0, boxes: [] }));
      if (box.counted) s[item.flight] += 1;
      s.boxes.push({ flight: item.flight, date: item.date, box });
    }
  }
  const order = (s: EvidenceSection) => s.from ?? -1;
  return [...sections.values()].sort((a, b) => a.oz.localeCompare(b.oz, undefined, { numeric: true }) || order(a) - order(b));
}
