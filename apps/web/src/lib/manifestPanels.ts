/** Readers for the optional manifest sections the Methodology panels render; each returns null or [] when its section is absent. */
import {
  FRONTEND_TO_MANIFEST_KEY,
  type Ci95,
  type DeltaWithCi,
  type Manifest,
  type ManifestClassifier,
  type VolatilityEntry,
} from '@/api/manifest'

// ── Formatting ────────────────────────────────────────────────────────────────────────────────
export const fmt2 = (v: number | null | undefined) => (v == null ? '-' : v.toFixed(2))
export const fmt3 = (v: number | null | undefined) => (v == null ? '-' : v.toFixed(3))
export const signed3 = (v: number | null | undefined) => (v == null ? '-' : `${v >= 0 ? '+' : ''}${v.toFixed(3)}`)
export const ciText = (ci: Ci95 | null | undefined) => (ci ? `[${ci[0].toFixed(3)}, ${ci[1].toFixed(3)}]` : '-')
export const pretty = (name: string) => name.replace(/_/g, ' ')
/** Coverage is served as a fraction; tolerate a percentage if the pipeline ever switches. */
export const covPct = (v: number | null | undefined) => (v == null ? '-' : `${(v > 1.5 ? v : v * 100).toFixed(0)}%`)
const num = (v: unknown): number | null => (typeof v === 'number' && Number.isFinite(v) ? v : null)

export function manifestClassifier(manifest: Manifest, frontendKey: string): ManifestClassifier | null {
  const key = FRONTEND_TO_MANIFEST_KEY[frontendKey]
  return key ? (manifest.commodities?.[key]?.classifier ?? null) : null
}

// ── Ablation: price only vs tension only vs everything ────────────────────────────────────────
const ABLATION_ORDER = ['price_only', 'tension_only', 'all']
const ABLATION_LABELS: Record<string, string> = {
  price_only: 'Price only',
  tension_only: 'Tension only',
  all: 'All features',
}

export interface AblationRow {
  name: string
  label: string
  nFeatures: number | null
  pr: number | null
  brierSkill: number | null
  roc: number | null
}
export interface AblationPanel {
  rows: AblationRow[]
  delta: DeltaWithCi | null
  verdict: string
}

/** One sentence on whether the all-vs-price PR-AUC interval clears zero. */
export function ablationVerdict(d: DeltaWithCi | null): string {
  if (!d || d.value == null) {
    return 'No all-versus-price delta was reported for this commodity, so the ablation is descriptive only.'
  }
  const v = d.value
  const ci = d.ci95
  const direction = v >= 0 ? 'raises' : 'lowers'
  if (!ci) {
    return `Adding the tension features ${direction} PR-AUC by ${signed3(v)}, but no interval was reported, so the difference cannot be separated from noise.`
  }
  const excludesZero = (ci[0] > 0 && ci[1] > 0) || (ci[0] < 0 && ci[1] < 0)
  if (excludesZero) {
    return `Adding the tension features ${direction} PR-AUC by ${signed3(v)} with a 95% interval of ${ciText(ci)} that excludes zero: the difference is unlikely to be noise.`
  }
  // an interval that only just crosses zero (under a tenth of its width) is suggestive, not null
  const width = ci[1] - ci[0]
  const borderline = width > 0 && (v > 0 ? -ci[0] : ci[1]) < 0.1 * width
  return borderline
    ? `Adding the tension features ${direction} PR-AUC by ${signed3(v)}; the 95% interval ${ciText(ci)} only just includes zero, so the gain is suggestive but not significant at the 5% level.`
    : `Adding the tension features ${direction} PR-AUC by ${signed3(v)}, but the 95% interval ${ciText(ci)} includes zero: price history alone explains the ranking.`
}

export function ablationFor(manifest: Manifest, frontendKey: string): AblationPanel | null {
  const ab = manifestClassifier(manifest, frontendKey)?.ablation
  const groups = ab?.groups
  if (!ab || !groups || !Object.keys(groups).length) return null
  const names = [
    ...ABLATION_ORDER.filter(n => n in groups),
    ...Object.keys(groups).filter(n => !ABLATION_ORDER.includes(n)),
  ]
  const rows: AblationRow[] = names.map(name => {
    const g = groups[name] ?? {}
    return {
      name,
      label: ABLATION_LABELS[name] ?? pretty(name),
      nFeatures: g.n_features ?? null,
      pr: g.test_pr ?? null,
      brierSkill: g.test_brier_skill ?? null,
      roc: g.test_roc ?? null,
    }
  })
  const delta = ab.delta_all_vs_price?.pr_auc ?? null
  return { rows, delta, verdict: ablationVerdict(delta) }
}

/** All-versus-price deltas (PR-AUC, ROC-AUC) with their 95% intervals, for the forest plot. */
export function ablationDeltasFor(manifest: Manifest, frontendKey: string): { metric: string; label: string; value: number; ci: Ci95 }[] {
  const d = manifestClassifier(manifest, frontendKey)?.ablation?.delta_all_vs_price
  const out: { metric: string; label: string; value: number; ci: Ci95 }[] = []
  for (const [metric, label] of [['pr_auc', 'PR-AUC'], ['roc_auc', 'ROC-AUC']] as const) {
    const e = d?.[metric]
    if (e?.value != null && e.ci95) out.push({ metric, label, value: e.value, ci: e.ci95 })
  }
  return out
}

// ── Volatility models ─────────────────────────────────────────────────────────────────────────
export interface VolRow {
  model: string
  qlike: number | null
  crps: number | null
  cov90: number | null
  cov50: number | null
  dmQlike: number | null
  dmCrps: number | null
  best: boolean
}
export interface VolPanel {
  rows: VolRow[]
  bestQlike: string | null
  bestCrps: string | null
  tension: string | null
}

export function tensionLine(v: VolatilityEntry): string | null {
  const t = v.tension_adds_value
  if (!t) return null
  const parts: string[] = []
  if (t.qlike_delta != null) {
    const ci = t.qlike_delta_ci95 ? ` 95% CI ${ciText(t.qlike_delta_ci95)}` : ''
    parts.push(`QLIKE ${signed3(t.qlike_delta)}${ci}${t.qlike_dm_p != null ? `, DM p ${fmt2(t.qlike_dm_p)}` : ''}`)
  }
  if (t.crps_delta != null) {
    parts.push(`CRPS ${signed3(t.crps_delta)}${t.crps_dm_p != null ? `, DM p ${fmt2(t.crps_dm_p)}` : ''}`)
  }
  if (!parts.length) return null
  const helps = (t.qlike_delta ?? 0) < 0 && (t.qlike_dm_p ?? 1) <= 0.1
  const verdict = helps
    ? 'The tension term lowers QLIKE by a margin the Diebold-Mariano test separates from zero.'
    : 'Negative deltas favour the tension term, but nothing here is significant at the 10% level.'
  return `Tension term in the volatility model: ${parts.join(' · ')}. ${verdict}`
}

export function volatilityFor(manifest: Manifest, frontendKey: string): VolPanel | null {
  const key = FRONTEND_TO_MANIFEST_KEY[frontendKey]
  const v = key ? (manifest.volatility?.[key] ?? null) : null
  const models = v?.models
  if (!v || !models || !Object.keys(models).length) return null
  const best = v.best_by_qlike ?? null
  const rows: VolRow[] = Object.entries(models)
    .map(([model, m]) => ({
      model,
      qlike: m.qlike ?? null,
      crps: m.crps ?? null,
      cov90: m.cov90 ?? null,
      cov50: m.cov50 ?? null,
      dmQlike: m.dm_p_qlike_vs_constant ?? null,
      dmCrps: m.dm_p_crps_vs_constant ?? null,
      best: model === best,
    }))
    .sort((a, b) => (a.qlike ?? Infinity) - (b.qlike ?? Infinity))
  return { rows, bestQlike: best, bestCrps: v.best_by_crps ?? null, tension: tensionLine(v) }
}

// ── Candidate model families and label-rule variants ──────────────────────────────────────────
export interface CandidateRow {
  name: string
  score: number | null
  roc: number | null
  pr: number | null
  brierSkill: number | null
  selected: boolean
}
export interface VariantRow {
  name: string
  labelRule: string | null
  months: string
  baseRate: number | null
  roc: number | null
  rocCi: Ci95 | null
  pr: number | null
  brierSkill: number | null
}

/** The promoted candidate: the name in the promoted model string, else the best selection score. */
export function selectedCandidate(cl: ManifestClassifier | null, names: string[]): string | null {
  const model = (cl?.model ?? '').toLowerCase()
  const direct = model ? names.find(n => model.includes(n.toLowerCase())) : undefined
  if (direct) return direct
  const scores = cl?.selection?.candidates ?? {}
  const scored = names
    .map(n => [n, num(scores[n])] as const)
    .filter((e): e is readonly [string, number] => e[1] !== null)
  if (!scored.length) return null
  const rule = (cl?.selection?.rule ?? '').toLowerCase()
  const lowerIsBetter = /\b(min|minimum|lowest|smallest)\b/.test(rule) || rule.includes('brier') || rule.includes('loss')
  return scored.reduce((best, e) => ((lowerIsBetter ? e[1] < best[1] : e[1] > best[1]) ? e : best))[0]
}

/** One sentence when a candidate borrowed hyperparameters from the pooled search or a preset. */
export function hpoFallbackNote(cl: ManifestClassifier | null, names: string[]): string | null {
  const models = cl?.hpo?.models ?? {}
  const borrowed = names.filter(n => models[n]?.fallback_from)
  if (!borrowed.length) return null
  const first = models[borrowed[0]]
  const source = first?.fallback_from === 'pooled' ? 'the pooled three-commodity search' : 'a conservative preset'
  const reason = first?.reason ?? 'the tuning sample could not rank the trials'
  return `Hyperparameters for ${borrowed.join(' and ')} come from ${source}: ${reason} before the tuning cut-off.`
}

export function candidatesFor(manifest: Manifest, frontendKey: string): { rows: CandidateRow[]; rule: string | null; note: string | null } | null {
  const cl = manifestClassifier(manifest, frontendKey)
  const cands = cl?.candidates
  if (!cands || !Object.keys(cands).length) return null
  const scores = cl?.selection?.candidates ?? {}
  const names = Object.keys(cands)
  const picked = selectedCandidate(cl, names)
  const rows: CandidateRow[] = names.map(name => ({
    name,
    score: num(scores[name]),
    roc: num(cands[name]?.test_roc),
    pr: num(cands[name]?.test_pr),
    brierSkill: num(cands[name]?.test_brier_skill),
    selected: name === picked,
  }))
  return { rows, rule: cl?.selection?.rule ?? null, note: hpoFallbackNote(cl, names) }
}

export function variantsFor(manifest: Manifest, frontendKey: string): VariantRow[] {
  const variants = manifestClassifier(manifest, frontendKey)?.variants
  if (!variants) return []
  return Object.entries(variants).map(([name, v]) => ({
    name,
    labelRule: v.label_rule ?? null,
    months: v.oow_months == null ? '-' : `${v.oow_positives ?? '?'}/${v.oow_months}`,
    baseRate: v.base_rate ?? null,
    roc: v.test_roc ?? null,
    rocCi: v.ci95_roc ?? null,
    pr: v.test_pr ?? null,
    brierSkill: v.test_brier_skill ?? null,
  }))
}
