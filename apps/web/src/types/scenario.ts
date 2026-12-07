import type { RiskLevel } from './prediction'

/** Percent shifts applied to the model's price features; zeros reproduce the baseline. */
export interface PriceInputs {
  /** last close vs the month's average, percentage points */
  gap: number
  /** last month's move, percentage points */
  move: number
  /** recent volatility, percent change */
  vol: number
}

export interface PriceScenarioResult {
  commodity: 'oil' | 'wheat' | 'gas'
  shockProbability: number
  baselineProbability: number
  riskLevel: RiskLevel
  threshold: number
  /** month of the feature row the scenario starts from (YYYY-MM-DD) */
  snapshotMonth: string
  featuresMoved: string[]
  inputs: PriceInputs
}

export interface PricePreset extends PriceInputs {
  id: string
  label: string
  description: string
  predictions: Record<'oil' | 'wheat' | 'gas', PriceScenarioResult>
}

export interface PriceScenarioConfig {
  scenarios: PricePreset[]
  ranges: Record<keyof PriceInputs, [number, number]>
  /** inputs that can move each commodity's model */
  applicable?: Partial<Record<'oil' | 'wheat' | 'gas', (keyof PriceInputs)[]>>
}

/** express/data/model_metadata.json, written by `tensionindex run --stage serve_data`. */
export interface ModelMeta {
  commodity: string
  frontend_key: string
  display?: string
  label?: string
  method?: 'rolling_origin' | 'frozen' | string
  train_end?: string
  clf_type: string
  clf_auc_reported: number
  clf_pr_auc?: number | null
  clf_threshold?: number
  clf_threshold_rule?: string
  clf_f1?: number
  clf_precision?: number
  clf_recall?: number
  clf_base_rate?: number | null
  clf_oow_months?: number | null
  clf_oow_positives?: number | null
  clf_roc_ci95?: [number, number] | null
  degenerate_operating_point?: boolean
  forecast_model?: string | null
  forecast_holdout?: string | null
  forecast_h1_mape?: number | null
  forecast_h1_naive_mape?: number | null
  forecast_h1_mase?: number | null
  forecast_h1_dm_p_vs_naive?: number | null
  forecast_h1_ci90_coverage?: number | null
  forecast_last_obs?: string | null
  forecast_rmse?: number | null
  forecast_mape?: number | null
  reliability_notes: string[]
  low_confidence: boolean
  feature_coverage_end?: string | null
}
