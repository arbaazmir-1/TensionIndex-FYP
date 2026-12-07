import { expressClient, fastapiClient } from './client'
import type { GtiComposite, GtiEstimate, GtiSeriesInfo, GtiTimelines, GtiTimePoint } from '@/types/gti'
import type { GrangerResult } from '@/types/api'

interface GtiCompositeResponse {
  date: string
  gti: number
  conflict_sub: number
  climate_sub: number
  n_countries?: number | null
  riskLevel: 'low' | 'elevated' | 'high'
  historicalMax: number
  method?: string | null
  coverage_end?: string | null
  reference_window?: [string, string] | null
  n_stable_countries?: number | null
  corr_with_time?: number | null
  note?: string | null
  estimated?: boolean
  estimate?: GtiEstimate | null
  series?: Record<'global' | 'africa_long_run', RawSeriesInfo | null>
}

interface RawSeriesInfo {
  n_countries?: number | null
  start?: string | null
  reference_window?: [string, string] | null
  regions?: Record<string, number> | null
  estimate?: GtiEstimate | null
}

const years = (rw?: [string, string] | null, fallback = '') => (rw ? `${rw[0].slice(0, 4)}-${rw[1].slice(0, 4)}` : fallback)

const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']

export async function fetchGti(): Promise<GtiComposite> {
  const r = await fastapiClient.get('api/gti/composite').json<GtiCompositeResponse>()
  const [y, m] = r.date.split('-')
  const asOfDate = `${MONTHS[parseInt(m, 10) - 1]} ${y}`
  const above = r.conflict_sub >= 100
  const refYears = years(r.reference_window, '2018-2019')
  const lr = r.series?.africa_long_run
  const longRun: GtiSeriesInfo | null = lr
    ? { nCountries: lr.n_countries ?? null, start: lr.start ?? null, referenceYears: years(lr.reference_window, '2003-2019'), estimate: lr.estimate ?? null }
    : null
  const regions = r.series?.global?.regions

  return {
    score: r.gti,
    riskLevel: r.riskLevel,
    asOfDate,
    conflictAboveReference: above,
    conflictAboveP95: above,
    historicalMax: r.historicalMax,
    method: r.method ?? null,
    coverageEnd: r.coverage_end ?? null,
    referenceWindow: r.reference_window ?? null,
    nStableCountries: r.n_stable_countries ?? null,
    nCountries: r.n_countries ?? null,
    corrWithTime: r.corr_with_time ?? null,
    note: r.note ?? null,
    estimated: r.estimated ?? false,
    estimate: r.estimate ?? null,
    referenceYears: refYears,
    nRegions: regions ? Object.keys(regions).length : null,
    longRun,
    conflict: {
      label: 'Conflict',
      score: r.conflict_sub,
      weight: 0.6,
      color: '#A0412A',
      bars: [{ label: `Fatalities per covered country-month (${r.n_stable_countries ?? 'global'} ACLED countries), 100 = ${refYears} max`, value: Math.min(r.conflict_sub, 100) }],
    },
    climate: {
      label: 'Disaster',
      score: r.climate_sub,
      weight: 0.4,
      color: '#4A6B8A',
      bars: [{ label: 'EM-DAT deaths and affected, 100 = 2003-19 max', value: Math.min(r.climate_sub, 100) }],
    },
  }
}

interface ExpressGtiRow {
  date: string
  gti: number
  conflict_sub: number
  climate_sub: number
  estimated?: boolean
}

const toPoints = (rows?: ExpressGtiRow[]): GtiTimePoint[] =>
  (rows ?? []).map(r => ({ date: r.date, score: r.gti, estimated: r.estimated ?? false }))

export async function fetchGtiTimeline(): Promise<GtiTimelines> {
  const s = await expressClient.get('api/gti').json<Record<'global' | 'africa_long_run', ExpressGtiRow[]>>()
  return { global: toPoints(s.global), africaLongRun: toPoints(s.africa_long_run) }
}

interface ExpressGrangerRow {
  commodity: string
  exog_variable: string
  label?: string
  channel?: string
  lag: number
  f_statistic: number | null
  p_value: number
  p_value_fdr: number
  validated_fdr: boolean
  x_transform?: string
  y_transform?: string
  n_obs?: number
  spec?: string | null
  direction?: string | null
}

function mapRow(r: ExpressGrangerRow): GrangerResult {
  return {
    commodity: r.commodity as 'brent' | 'wheat' | 'gas',
    exogVariable: r.exog_variable,
    label: r.label,
    channel: r.channel,
    lag: r.lag,
    fStatistic: r.f_statistic,
    pValue: r.p_value,
    pValueFdr: r.p_value_fdr,
    validatedFdr: r.validated_fdr,
    xTransform: r.x_transform,
    yTransform: r.y_transform,
    nObs: r.n_obs,
    spec: r.spec ?? null,
    direction: r.direction ?? null,
  }
}

export async function fetchGrangerResults(): Promise<GrangerResult[]> {
  const rows = await expressClient.get('api/granger').json<ExpressGrangerRow[]>()
  return rows.map(mapRow)
}

export async function fetchValidatedGrangerResults(): Promise<GrangerResult[]> {
  const rows = await expressClient.get('api/granger?validated_fdr=true').json<ExpressGrangerRow[]>()
  return rows.map(mapRow)
}
