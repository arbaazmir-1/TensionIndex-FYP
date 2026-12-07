export interface GtiSubScore {
  label: string
  score: number
  weight: number
  color: string
  bars: GtiBar[]
}

export interface GtiBar {
  label: string
  value: number
}

export interface GtiComposite {
  score: number
  riskLevel: 'low' | 'elevated' | 'high'
  conflict: GtiSubScore
  climate: GtiSubScore
  asOfDate: string
  /** True when the conflict sub-score exceeds the reference maximum (100). */
  conflictAboveReference: boolean
  /** Same as conflictAboveReference. */
  conflictAboveP95: boolean
  historicalMax: number
  method?: string | null
  coverageEnd?: string | null
  referenceWindow?: [string, string] | null
  nStableCountries?: number | null
  nCountries?: number | null
  corrWithTime?: number | null
  note?: string | null
  /** True when the latest month is estimated from ACLED's monthly aggregates. */
  estimated?: boolean
  estimate?: GtiEstimate | null
  /** Years of the conflict reference window, e.g. '2018-2019'. */
  referenceYears: string
  nRegions?: number | null
  /** The secondary series: 46 countries covered since 2003, all in Africa. */
  longRun?: GtiSeriesInfo | null
}

export interface GtiSeriesInfo {
  nCountries: number | null
  start: string | null
  referenceYears: string
  estimate?: GtiEstimate | null
}

export interface GtiEstimate {
  first: string | null
  last: string | null
  backtest?: { months: number; conflict_sub: { mae: number; max_abs_error: number; corr: number } } | null
}

export interface GtiTimePoint {
  date: string
  score: number
  estimated?: boolean
}

export interface GtiTimelines {
  global: GtiTimePoint[]
  africaLongRun: GtiTimePoint[]
}
