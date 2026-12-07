/** outputs/metrics/metrics_manifest.json as served at /api/manifest; every section is optional. */
import { fastapiClient } from './client'

export type Ci95 = [number, number]

export interface DeltaWithCi {
  value?: number | null
  ci95?: Ci95 | null
}

/** One feature-group fit in the ablation study (price_only / tension_only / all). */
export interface AblationGroup {
  n_features?: number | null
  test_roc?: number | null
  test_pr?: number | null
  test_brier?: number | null
  test_brier_skill?: number | null
}

export interface ClassifierAblation {
  groups?: Record<string, AblationGroup>
  delta_all_vs_price?: Record<string, DeltaWithCi>
  delta_tension_vs_price?: Record<string, DeltaWithCi>
}

/** One label-rule variant (direction / two-sided / volatility regime). */
export interface ClassifierVariant {
  label_rule?: string | null
  oow_months?: number | null
  oow_positives?: number | null
  base_rate?: number | null
  test_roc?: number | null
  test_pr?: number | null
  test_brier_skill?: number | null
  ci95_roc?: Ci95 | null
}

/** One candidate model family (boosting / LogisticNet / pooled). */
export type ClassifierCandidate = Record<string, number | string | null | undefined>

export interface ClassifierSelection {
  rule?: string | null
  candidates?: Record<string, number | null>
}

/** Where one candidate's hyperparameters came from: its own search, the pooled search or a preset. */
export interface ClassifierHpoModel {
  cv_pr_auc?: number | null
  informative?: boolean | null
  fallback_from?: string | null
  reason?: string | null
}

export interface ClassifierHpo {
  train_end?: string | null
  models?: Record<string, ClassifierHpoModel> | null
  tuning_sample?: { n_rows?: number | null; n_pos?: number | null; reason?: string | null } | null
}

export interface ManifestClassifier {
  model?: string | null
  method?: string | null
  train_end?: string | null
  base_rate?: number | null
  metrics?: Record<string, number | null>
  ci95?: Record<string, Ci95 | null>
  ablation?: ClassifierAblation | null
  variants?: Record<string, ClassifierVariant> | null
  candidates?: Record<string, ClassifierCandidate> | null
  selection?: ClassifierSelection | null
  hpo?: ClassifierHpo | null
}

export interface ManifestCommodity {
  display?: string
  frontend_key?: string
  classifier?: ManifestClassifier
}

export interface VolatilityModel {
  qlike?: number | null
  crps?: number | null
  cov90?: number | null
  cov50?: number | null
  dm_p_qlike_vs_constant?: number | null
  dm_p_crps_vs_constant?: number | null
}

export interface VolatilityTensionValue {
  qlike_delta?: number | null
  qlike_dm_p?: number | null
  crps_delta?: number | null
  crps_dm_p?: number | null
  qlike_delta_ci95?: Ci95 | null
}

export interface VolatilityEntry {
  models?: Record<string, VolatilityModel>
  best_by_qlike?: string | null
  best_by_crps?: string | null
  tension_adds_value?: VolatilityTensionValue | null
}

export interface DataVintage {
  file?: string | null
  mtime?: string | null
  last_month?: string | null
  last_event?: string | null
  updated_on?: string | null
}

export interface Manifest {
  generated?: string
  package_version?: string
  git_sha?: string
  feature_coverage_end?: string | null
  data_vintages?: Record<string, DataVintage>
  commodities?: Record<string, ManifestCommodity>
  volatility?: Record<string, VolatilityEntry> | null
  pooled?: Record<string, unknown> | null
}

/** Manifest keys are the pipeline's internal keys; the dashboard routes by frontend key. */
export const FRONTEND_TO_MANIFEST_KEY: Record<string, string> = { oil: 'brent', wheat: 'wheat', gas: 'natgas' }

export async function fetchManifest(): Promise<Manifest> {
  return fastapiClient.get('api/manifest').json<Manifest>()
}
