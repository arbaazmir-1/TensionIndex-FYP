import type { CommodityKey } from './commodity'

export type RiskLevel = 'low' | 'elevated' | 'high'

export interface ForecastPoint {
  label: string
  value: number | null
  upperBand: number | null
  lowerBand: number | null
  isForecast: boolean
}

export interface ForecastData {
  commodity: CommodityKey
  points: ForecastPoint[]
  /** Live forecast metadata (from arima_live_forecasts.json) */
  model?: string | null
  lastObs?: string | null
  pointType?: string | null
  generated?: string | null
  /** True when every forecast month is already in the past (data not refreshed) */
  forecastStale?: boolean
  monthsDropped?: number
  horizon?: number
}

export interface FeatureImportanceItem {
  feature: string
  label: string
  importance: number
  color: string
  evaluatedOn?: string | null
}

export interface ArimaxInfo {
  model: string | null
  rmse: number | null
  mae: number | null
  mape: number | null
  converged: boolean | null
  conditionalExog: boolean
  holdout: string
  h1WalkforwardMape: number | null
}

export interface ModelInfo {
  commodity: string
  label?: string | null
  clfType: string
  clfMethod?: string | null
  clfTrainEnd?: string | null
  clfRocAuc: number
  clfRocCi95?: [number, number] | null
  clfPrAuc?: number
  clfBaseRate?: number | null
  clfThreshold: number
  clfThresholdRule?: string | null
  clfF1: number
  clfPrecision: number
  clfRecall: number
  clfOowMonths?: number | null
  clfOowPositives?: number | null
  clfDegenerate?: boolean
  /** Walk-forward one-step-ahead ARIMA figures */
  forecastModel?: string | null
  forecastOrder?: number[] | null
  forecastSeasonalOrder?: number[] | null
  forecastHoldout?: string | null
  forecastRmse?: number | null
  forecastMape?: number | null
  forecastMase?: number | null
  forecastNaiveMape?: number | null
  forecastDmPvsNaive?: number | null
  forecastCi90Coverage?: number | null
  forecastPointType?: string | null
  /** Conditional ARIMAX static-holdout numbers */
  arimaxType?: string | null
  arimaxOrder?: number[] | null
  arimaxRmse?: number | null
  arimaxMae?: number | null
  arimaxMape?: number | null
  arimax?: ArimaxInfo | null
  validatedExog: string[] | null
  validatedExogNote: string
  sliderNote?: string
  featureCoverageEnd?: string | null
}

/** "model_rescore": classifier re-scored on the latest feature row; "illustrative_delta": stored baseline when the bundle or snapshot is missing. */
export type ScoringMode = 'model_rescore' | 'illustrative_delta'

export interface PredictionResponse {
  commodity: CommodityKey
  shockProbability: number
  baselineProbability?: number
  baselineSource?: string | null
  baselineDate?: string | null
  featuresComplete?: boolean
  riskLevel: RiskLevel
  scoringMode?: ScoringMode
  /** Month of the feature row scenarios start from (YYYY-MM-DD), null when illustrative. */
  snapshotMonth?: string | null
  scoringNote?: string
  forecast: ForecastData
  featureImportance: FeatureImportanceItem[]
  forecast_note?: string
  low_confidence?: boolean
  modelInfo?: ModelInfo
}
