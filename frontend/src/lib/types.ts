/** The contract bill of quantities (Leistungsverzeichnis), as read from the company's GAEB file. */

export interface Party {
  name: string;
  street?: string;
  postcode?: string;
  city?: string;
}

/** One level of the item numbering (OZ mask), e.g. two digits for the section, four for the item. */
export interface BreakdownLevel {
  type: 'Lot' | 'BoQLevel' | 'Item' | 'Index';
  length: number;
}

export interface ContractItem {
  /** Full item number (Ordnungszahl), the category numbers and item number joined by dots: "01.0030". */
  oz: string;
  rnoPart: string;
  rnoIndex?: string;
  shortText: string;
  /** Long text paragraphs, written back into invoices because GAEB requires a long text per item. */
  longText: string[];
  unit: string;
  /** Quantity in the contract. */
  qty: number;
  /** Contract unit price, net. */
  unitPrice: number;
}

export interface ContractCategory {
  rnoPart: string;
  label: string;
  categories: ContractCategory[];
  items: ContractItem[];
}

export interface ContractBoQ {
  projectName: string;
  projectNumber: string;
  boqId: string;
  boqName: string;
  boqLabel: string;
  currency: string;
  vatPercent: number;
  owner?: Party;
  contractor?: Party;
  breakdown: BreakdownLevel[];
  categories: ContractCategory[];
  /** File name the bill was read from. */
  source: string;
}

/** Side of the road a measurement covers: left, right or both (full width). */
export type Side = 'L' | 'R' | 'B';

/** The processing pipeline's own confidence: "ok", or "check" when it wants someone to look on site. */
export type MeasureStatus = 'ok' | 'check';

/** One measured quantity: one contract item over one road section. Produced by the processing pipeline. */
export interface Measurement {
  id: string;
  /** Contract item number this quantity belongs to. */
  oz: string;
  unit: string;
  /** Station along the road axis, in metres. */
  stationFrom: number;
  stationTo: number;
  side: Side;
  /** Quantity measured at the previous flight (the basis of the last invoice). */
  qtyPrevious: number;
  /** Quantity measured at the current flight: total built to date. */
  qtyCumulative: number;
  /** Quantity for the period as the pipeline stated it; checked against cumulative minus previous. */
  qtyPeriod?: number;
  /** Measurement uncertainty, plus or minus, in the same unit. */
  uncertainty: number;
  method: string;
  /**
   * The ATV (VOB/C trade standard) whose section 5 the processing measured this row by, as its
   * five-digit DIN number, e.g. "18317". Checked against the ATV of the contract item.
   */
  atv?: string;
  /** Reference to the map sheet or image that shows this quantity. */
  evidenceRef?: string;
  status: MeasureStatus;
  note?: string;
}

export interface MeasurementSet {
  project: { name: string; number: string };
  flights: { previous: string; current: string };
  quality?: {
    /** Height offset left between the two flights after alignment, in metres. */
    alignmentOffsetM?: number;
    /** Spread of the height differences on unchanged surfaces, in metres. */
    alignmentNoiseM?: number;
    /** Share of the design area covered by both flights, in percent. */
    coveragePct?: number;
  };
  measurements: Measurement[];
  source: string;
  /** The processing only played its steps (its demo pipeline): the quantities are prepared, not measured. */
  simulated?: boolean;
}

export type Severity = 'critical' | 'warning' | 'info';

export type RiskCode =
  | 'not_in_contract'
  | 'unit_mismatch'
  | 'invalid_values'
  | 'fractional_count'
  | 'atv_mismatch'
  | 'over_contract'
  | 'near_contract_limit'
  | 'high_uncertainty'
  | 'pipeline_check'
  | 'negative_period'
  | 'overlap'
  | 'missing_evidence'
  | 'period_mismatch'
  | 'alignment'
  | 'coverage';

export interface Risk {
  id: string;
  code: RiskCode;
  severity: Severity;
  oz?: string;
  measurementIds: string[];
  /** Values the message needs, e.g. the percentage of the contract quantity. */
  params: Record<string, string | number>;
}
