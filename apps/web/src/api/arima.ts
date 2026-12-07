import { fastapiClient } from './client'

/** One row per commodity: walk-forward one-step-ahead ARIMA against the naive baseline. */
export interface ArimaMetricsRow {
  commodity: string
  model: string | null
  holdout: string | null
  horizon: number
  rmse: number | null
  mae: number | null
  mape: number | null
  mase: number | null
  ci90Coverage: number | null
  naiveMape: number | null
  randomWalkMape: number | null
  dmPvsNaive: number | null
  nTrain: number | null
  nTest: number | null
  trainEnd: string | null
  testStart: string | null
  testEnd: string | null
  aic: number | null
  converged: boolean
}

export interface ClassifierMetricsRow {
  commodity: string
  model: string
  method: 'rolling_origin' | 'frozen' | string
  trainEnd: string
  bestLabel: string
  labelRule: string
  threshold: number
  thresholdRule: string
  testF1: number
  testPrecision: number
  testRecall: number
  testAcc: number
  testRoc: number
  testPr: number
  testBrier: number | null
  baseRate: number | null
  flagRate: number | null
  oowMonths: number | null
  oowPositives: number | null
  testStart: string | null
  testEnd: string | null
  ci95: Record<string, [number, number]> | null
  degenerate: boolean
  /** probability calibration method recorded by the pipeline (null when raw scores are served) */
  calibration?: string | null
  promotionCheck: Record<string, unknown> | null
  windows: Record<string, unknown>[] | null
}

export interface ShapRow {
  feature: string
  label: string
  shapImportance: number
  permutationImportance: number
  permutationImportanceStd?: number
  nWindows?: number
  evaluatedOn?: string | null
}

/** /api/forecast-evaluation: commodity -> holdout -> models -> byHorizon -> metric -> value */
export interface ForecastModelEval {
  family: 'arima' | 'arimax' | 'baseline' | 'random_walk' | string
  converged: string | boolean | null
  conditionalExog: string | boolean | null
  byHorizon: Record<string, Record<string, number | null>>
}
export interface ForecastHoldoutEval {
  trainEnd: string
  testStart: string
  testEnd: string
  models: Record<string, ForecastModelEval>
}
export type ForecastEvaluation = Record<string, Record<string, ForecastHoldoutEval>>

export async function fetchArimaMetrics(): Promise<ArimaMetricsRow[]> {
  return fastapiClient.get('api/arima-forecasts').json<ArimaMetricsRow[]>()
}

export async function fetchClassifierMetrics(): Promise<Record<string, ClassifierMetricsRow>> {
  return fastapiClient.get('api/classifier-metrics').json<Record<string, ClassifierMetricsRow>>()
}

export async function fetchShapImportance(commodity: 'oil' | 'wheat' | 'gas' = 'oil'): Promise<ShapRow[]> {
  return fastapiClient.get(`api/shap?commodity=${commodity}`).json<ShapRow[]>()
}

export async function fetchForecastEvaluation(): Promise<ForecastEvaluation> {
  return fastapiClient.get('api/forecast-evaluation').json<ForecastEvaluation>()
}

// ── Shock probability history (/api/shock-history/{commodity}) ──────────────

export type ProbSourceKind = 'in_sample' | 'oow' | 'live'

/** One month of the served classifier output with the realised label. */
export interface ShockHistoryRow {
  month: string
  price: number
  monthlyReturn: number | null
  actualShock: 0 | 1
  /** calibrated probability, 0 to 1 */
  shockProb: number
  threshold: number
  predictedShock: 0 | 1
  probSource: ProbSourceKind | string
  featuresComplete: boolean
}

export async function fetchShockHistory(commodity: 'oil' | 'wheat' | 'gas'): Promise<ShockHistoryRow[]> {
  return fastapiClient.get(`api/shock-history/${commodity}`).json<ShockHistoryRow[]>()
}

// ── Forecast paths (/api/forecast-paths/{commodity}?horizon=h) ──────────────

export interface ForecastPathRow {
  month: string
  model: string
  actual: number
  point: number
  /** 90% interval; null for the baseline models */
  lo: number | null
  hi: number | null
}

export interface ForecastPaths {
  commodity: string
  horizon: number
  models: string[]
  walkforward: ForecastPathRow[]
}

// ── Live 12-month forecast (/api/forecast-series/{commodity}) ──────────────

export interface ForecastSeriesPoint {
  date: string
  point: number
  ci_lower: number | null
  ci_upper: number | null
}

/** Only the month-end start is read from here; the ARIMA path comes from /predict. */
export interface ForecastSeries {
  commodity: string
  model?: string | null
  lastObs?: string | null
  /** No-change forecast from last month's closing daily price, with its empirical 90% band */
  monthEndSeries?: ForecastSeriesPoint[]
}

export async function fetchForecastSeries(commodity: 'oil' | 'wheat' | 'gas'): Promise<ForecastSeries> {
  return fastapiClient.get(`api/forecast-series/${commodity}`).json<ForecastSeries>()
}

export async function fetchForecastPaths(
  commodity: 'oil' | 'wheat' | 'gas',
  horizon: 1 | 3 | 6 | 12 = 1
): Promise<ForecastPaths> {
  return fastapiClient.get(`api/forecast-paths/${commodity}?horizon=${horizon}`).json<ForecastPaths>()
}

// Literature reference points; metric keys vary by paper, so all are optional.

export interface LiteratureReference {
  cite: string
  doi?: string
  url?: string
  freq?: string
  label?: string
  base_rate?: number
  design?: string
  note?: string
  metric?: string
  roc_auc?: number | string
  roc_auc_ci95?: [number, number]
  roc_auc_range?: [number, number]
  roc_auc_max?: number
  balanced_accuracy?: number
  detection_rate?: number
  false_alarm_rate?: number
  hit_rate?: number
  accuracy?: number
  precision?: number
  recall?: number
  f1?: number
  mape_random_walk?: number
  mape_arma?: number
  h1_mae_pct_arima?: number
  h1_mae_pct_naive?: number
  h1_trend_accuracy_arima?: number
  /** Same-metric comparisons the dashboard may draw; empty when the paper reports another metric. */
  compare?: LiteratureCompare[]
}

export interface LiteratureCompare {
  metric: 'roc_auc' | 'f1' | 'arima_mape_h1' | string
  value: number
  lower_is_better?: boolean
  note?: string
}

export interface LiteratureNotComparable {
  cite: string
  roc_auc?: number | string
  why: string
}

export interface LiteratureBenchmarks {
  references?: Partial<Record<'oil' | 'wheat' | 'gas', LiteratureReference[]>>
  notComparable?: LiteratureNotComparable[]
  chanceLevels?: { roc_auc?: number; pr_auc?: number | string }
  howToRead?: string
  compareRule?: string
  sourceOfTruth?: string
}

export async function fetchLiteratureBenchmarks(): Promise<LiteratureBenchmarks> {
  return fastapiClient.get('api/literature-benchmarks').json<LiteratureBenchmarks>()
}
