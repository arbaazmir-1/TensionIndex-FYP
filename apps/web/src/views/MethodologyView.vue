<script setup lang="ts">
  import { onMounted, computed, ref } from 'vue'
  import { useArimaStore } from '@/stores/arima'
  import { useGti } from '@/composables/useGti'
  import { useGtiStore } from '@/stores/gti'
  import {
    fetchLiteratureBenchmarks,
    type LiteratureBenchmarks,
    type LiteratureReference,
    type ForecastHoldoutEval,
  } from '@/api/arima'
  import {
    ablationFor as panelAblationFor,
    candidatesFor as panelCandidatesFor,
    variantsFor as panelVariantsFor,
    volatilityFor as panelVolatilityFor,
    ciText,
    covPct,
    fmt3,
    pretty,
    signed3,
  } from '@/lib/manifestPanels'
  import {
    METRIC_DEFS,
    metricNote,
    isMetricVisible,
    isMetricHeadline,
    getMetricValue,
  } from '@/config/commodityMetricVisibility'
  import PageHeader from '@/components/layout/PageHeader.vue'
  import SectionHeader from '@/components/shared/SectionHeader.vue'
  import CodeBlock from '@/components/shared/CodeBlock.vue'
  import SkeletonBlock from '@/components/shared/SkeletonBlock.vue'
  import ForecastPathsChart from '@/components/charts/ForecastPathsChart.vue'
  import ClassifierMetricsChart from '@/components/charts/ClassifierMetricsChart.vue'

  const arimaStore = useArimaStore()
  const pageLoading = ref(true)
  const pageError = ref<string | null>(null)
  const litBench = ref<LiteratureBenchmarks>({})

  onMounted(async () => {
    pageLoading.value = true
    pageError.value = null
    try {
      const [, , bench] = await Promise.all([
        arimaStore.fetchAll(),
        useGtiStore().fetchComposite().catch(() => null),
        fetchLiteratureBenchmarks().catch(() => ({}) as LiteratureBenchmarks),
      ])
      litBench.value = bench
    } catch (error) {
      pageError.value = error instanceof Error ? error.message : 'Failed to load methodology data.'
    } finally {
      pageLoading.value = false
    }
  })

  const KEY_TITLES: Record<string, string> = { oil: 'BRENT', wheat: 'WHEAT', gas: 'NATGAS' }

  const FORECAST_CODE = `Main:       month-end start, last month's closing daily price carried forward
Benchmarks: (S)ARIMA on log prices, order AIC-selected on the training sample only
            (the grid includes the random walk (0,1,0); non-converged fits excluded)
            naive (last monthly price) - drift - seasonal naive - random walk
Evaluation: expanding-origin walk-forward, annual refit, horizons 1 / 3 / 6 / 12
Scores:     MAPE - RMSE - MASE (scaled by in-sample naive MAE) - 90% interval coverage
            Diebold-Mariano test vs naive at every horizon`

  const CLF_CODE = `Labels:     fixed monthly-return thresholds per commodity (served, never hand-typed)
Method:     expanding-window retraining; each year's model is scored on the following
            12 months only (out-of-window); hyperparameters tuned on data <= 2014-12
            (a commodity with too few shock months there borrows the pooled search)
Features:   Brent and wheat: pre-registered sets; gas: full strict list, importance screen
            (rf_topk) refitted inside every training fold, never on test months
Candidates: boosting vs elastic-net logistic, chosen by mean TRAINING out-of-fold PR-AUC
Calibration: per-window Platt map on training out-of-fold predictions (ranking metrics stay raw)
Threshold:  per window, the (1 - training base rate) quantile of the scores produced
            before that window
Report:     ROC-AUC - PR-AUC vs base rate - F1 / precision / recall with 95% block-bootstrap CIs
            degeneracy flag when the operating point is no better than 'always shock'`

  const GRANGER_CODE = `Inputs:     predictors differenced (dlog GPR / GEPU, diff disaster score)
            volatility proxy = |log return| minus its trailing 24-month mean
Tests:      returns (lags 1-3) and volatility (lags 1-6), BOTH directions
Correction: Benjamini-Hochberg within each commodity x channel x direction (alpha 0.10)`

  const { nStableCountries } = useGti()
  const dataSources = computed(() => [
    { label: 'Brent crude, daily (monthly mean; partial months dropped)', source: 'FRED DCOILBRENTEU' },
    { label: 'Wheat US SRW and Natural Gas Europe, monthly', source: 'World Bank Pink Sheet' },
    { label: 'Henry Hub natural gas, monthly', source: 'FRED MHHNGSP' },
    { label: 'Daily futures closes: CBOT wheat ZW=F, Dutch TTF gas TTF=F', source: 'Yahoo Finance' },
    { label: `Conflict events (GTI: ${nStableCountries.value ?? 'the global set of'} countries covered since 2018, plus 46 African countries covered since 2003 for the long-run series)`, source: 'ACLED' },
    { label: 'Disasters', source: 'EM-DAT' },
    { label: 'Geopolitical risk (GPR, with country and regional indices)', source: 'Caldara and Iacoviello' },
    { label: 'Global economic policy uncertainty (GEPU)', source: 'Policy Uncertainty' },
    { label: 'VIX', source: 'CBOE via FRED' },
    { label: 'El Nino and La Nina (Nino 3.4)', source: 'NOAA PSL' },
    { label: 'FAO food price index', source: 'FAO' },
    { label: 'US crude oil inventories', source: 'EIA' },
    { label: 'US oil rig count', source: 'Baker Hughes' },
    { label: 'EU gas storage (DE, FR, NL)', source: 'GIE AGSI' },
    { label: 'Wheat stocks and balance', source: 'USDA' },
  ])

  // ── Walk-forward table (from /api/forecast-evaluation) ──────────────────────
  const HORIZONS = ['1', '3', '6', '12']
  interface WfRow { model: string; family: string; mape: (number | null)[]; mase: (number | null)[]; cov: number | null; dm: number | null }

  function walkforwardFor(key: string): { holdout: string; rows: WfRow[] } | null {
    const byHoldout = arimaStore.forecastEvaluation[key]
    if (!byHoldout) return null
    const name = Object.keys(byHoldout).find(h => h.startsWith('walkforward'))
    if (!name) return null
    const h: ForecastHoldoutEval = byHoldout[name]!
    const order = ['arima', 'arimax', 'random_walk', 'baseline']
    // The month-end start sits right after ARIMA; unknown families go last.
    const rank = (r: WfRow) => (r.model === 'month_end' ? 0.5 : order.includes(r.family) ? order.indexOf(r.family) : 99)
    const rows: WfRow[] = Object.entries(h.models)
      .map(([model, m]) => ({
        model,
        family: m.family,
        mape: HORIZONS.map(hz => m.byHorizon[hz]?.mape ?? null),
        mase: HORIZONS.map(hz => m.byHorizon[hz]?.mase ?? null),
        cov: m.byHorizon['1']?.ci90_coverage ?? null,
        dm: m.byHorizon['1']?.dm_p_vs_naive ?? null,
      }))
      .sort((a, b) => rank(a) - rank(b) || a.model.localeCompare(b.model))
    return { holdout: `${h.testStart.slice(0, 7)} to ${h.testEnd.slice(0, 7)}`, rows }
  }
  // Which commodities the month-end start beats naive for (h=1 MASE below naive, DM p < 0.05), and whether ARIMA is level everywhere.
  const monthEndWins = computed(() =>
    LIT_KEYS.filter(k => {
      const rows = walkforwardFor(k)?.rows ?? []
      const me = rows.find(r => r.model === 'month_end')
      const naive = rows.find(r => r.model === 'naive')
      return !!me && !!naive && me.dm != null && me.dm < 0.05 && (me.mase[0] ?? 9) < (naive.mase[0] ?? 0)
    }).map(k => KEY_TITLES[k].charAt(0) + KEY_TITLES[k].slice(1).toLowerCase())
  )
  const arimaLevel = computed(() => {
    const rows = LIT_KEYS.flatMap(k => walkforwardFor(k)?.rows.filter(r => r.family === 'arima') ?? [])
    return rows.length > 0 && rows.every(r => r.dm != null && r.dm > 0.10)
  })
  const MODEL_LABEL: Record<string, string> = { month_end: 'Month-end start' }
  const fmt1 = (v: number | null) => (v == null ? '-' : v.toFixed(1))
  const fmt2 = (v: number | null) => (v == null ? '-' : v.toFixed(2))
  // p-values: three decimals below 0.10 so small values (0.004) do not print as 0.00
  const fmtPv = (v: number | null) => (v == null ? '-' : v < 0.001 ? '<0.001' : v < 0.1 ? v.toFixed(3) : v.toFixed(2))

  // ── Published reference points (not targets); only the metric keys present are shown ──
  const LIT_KEYS = ['oil', 'wheat', 'gas'] as const
  type RefKey = keyof LiteratureReference
  const num3 = (v: unknown) => (typeof v === 'number' ? v.toFixed(3) : String(v))
  const pct = (v: unknown) => (typeof v === 'number' ? `${v.toFixed(2)}%` : String(v))
  const pair = (v: unknown, sep: string) =>
    Array.isArray(v) ? `${(v[0] as number).toFixed(2)}${sep}${(v[1] as number).toFixed(2)}` : String(v)
  const REF_METRICS: { key: RefKey; label: string; fmt: (v: unknown) => string }[] = [
    { key: 'roc_auc', label: 'ROC-AUC', fmt: num3 },
    { key: 'roc_auc_ci95', label: 'ROC-AUC 95% CI', fmt: v => `[${pair(v, ', ')}]` },
    { key: 'roc_auc_range', label: 'ROC-AUC range', fmt: v => pair(v, ' to ') },
    { key: 'roc_auc_max', label: 'ROC-AUC (best)', fmt: num3 },
    { key: 'balanced_accuracy', label: 'balanced accuracy', fmt: num3 },
    { key: 'detection_rate', label: 'detection rate', fmt: num3 },
    { key: 'hit_rate', label: 'hit rate', fmt: num3 },
    { key: 'false_alarm_rate', label: 'false-alarm rate', fmt: num3 },
    { key: 'accuracy', label: 'accuracy', fmt: num3 },
    { key: 'precision', label: 'precision', fmt: num3 },
    { key: 'recall', label: 'recall', fmt: num3 },
    { key: 'f1', label: 'F1', fmt: num3 },
    { key: 'mape_random_walk', label: 'MAPE random walk', fmt: pct },
    { key: 'mape_arma', label: 'MAPE ARMA', fmt: pct },
    { key: 'h1_mae_pct_arima', label: 'h=1 MAE ARIMA', fmt: pct },
    { key: 'h1_mae_pct_naive', label: 'h=1 MAE naive', fmt: pct },
    { key: 'h1_trend_accuracy_arima', label: 'h=1 trend accuracy ARIMA', fmt: num3 },
  ]
  function reportedOf(r: LiteratureReference): { label: string; value: string }[] {
    return REF_METRICS.filter(m => r[m.key] != null).map(m => ({ label: m.label, value: m.fmt(r[m.key]) }))
  }
  const refsFor = (key: 'oil' | 'wheat' | 'gas') => litBench.value.references?.[key] ?? []
  const refLink = (r: LiteratureReference) => (r.doi ? `https://doi.org/${r.doi}` : r.url ?? null)
  function oursFor(key: string): string | null {
    const m = arimaStore.classifierMetrics[key]
    if (!m) return null
    const roc = m.ci95?.roc_auc ? ` [${m.ci95.roc_auc[0].toFixed(2)}, ${m.ci95.roc_auc[1].toFixed(2)}]` : ''
    const pr = m.ci95?.pr_auc ? ` [${m.ci95.pr_auc[0].toFixed(2)}, ${m.ci95.pr_auc[1].toFixed(2)}]` : ''
    const base = m.baseRate != null ? ` · base rate ${(m.baseRate * 100).toFixed(0)}%` : ''
    return `ROC-AUC ${m.testRoc.toFixed(3)}${roc} · PR-AUC ${m.testPr.toFixed(3)}${pr}${base}`
  }
  const litLoaded = computed(() => LIT_KEYS.some(k => refsFor(k).length > 0))

  // Same-metric comparisons read from the API at render time.
  const arimaH1Mape = (key: string) =>
    walkforwardFor(key)?.rows.find(r => r.family === 'arima')?.mape[0] ?? null
  const OURS: Record<string, { label: string; fmt: (v: number) => string; ours: (key: string) => number | null }> = {
    roc_auc: { label: 'ROC', fmt: v => v.toFixed(2), ours: k => arimaStore.classifierMetrics[k]?.testRoc ?? null },
    f1: { label: 'F1', fmt: v => v.toFixed(2), ours: k => arimaStore.classifierMetrics[k]?.testF1 ?? null },
    arima_mape_h1: { label: 'MAPE', fmt: v => `${v.toFixed(1)}%`, ours: arimaH1Mape },
  }
  function comparisonsFor(key: string, r: LiteratureReference): { good: boolean; text: string; note: string }[] {
    return (r.compare ?? []).flatMap(c => {
      const m = OURS[c.metric]
      const ours = m?.ours(key)
      if (!m || ours == null) return []
      const lower = c.lower_is_better === true
      const diff = lower ? c.value - ours : ours - c.value
      const verdict = diff > 0 ? (lower ? 'Better' : 'Above') : diff < 0 ? (lower ? 'Worse' : 'Below') : 'Level'
      return [{ good: diff > 0, text: `${verdict} · ${m.label} ${m.fmt(ours)} vs ${m.fmt(c.value)}`, note: c.note ?? '' }]
    })
  }

  // ── Manifest-driven panels; each renders nothing when its section is absent ──
  const ablationFor = (key: string) => panelAblationFor(arimaStore.manifest, key)
  const volatilityFor = (key: string) => panelVolatilityFor(arimaStore.manifest, key)
  const candidatesFor = (key: string) => panelCandidatesFor(arimaStore.manifest, key)
  const variantsFor = (key: string) => panelVariantsFor(arimaStore.manifest, key)
  const ablationLoaded = computed(() => LIT_KEYS.some(k => ablationFor(k) !== null))
  const volatilityLoaded = computed(() => LIT_KEYS.some(k => volatilityFor(k) !== null))
</script>

<template>
  <div class="animate-fade-up">
    <PageHeader eyebrow="Research Design" title="Methodology" />

    <div class="grid-2">
      <section class="card method-card" v-reveal>
        <div class="label">FORECASTING</div>
        <h2 class="method-title">Month-end start, scored against naive and ARIMA</h2>
        <p class="method-body">
          The main forecast starts from last month's closing daily price: a month's average is partly
          known from where the previous month closed. ARIMA (orders AIC-selected on log prices using
          training data only, the random walk being a candidate) is the benchmark. Every model is
          scored the way it would be used: re-estimated each year on an expanding window and asked
          for 1, 3, 6 and 12-month-ahead forecasts from every month. Naive, drift, seasonal-naive
          and random-walk baselines are scored identically, MASE puts the errors on a common scale,
          and a Diebold-Mariano test says whether a model beats the naive forecast.
        </p>
        <CodeBlock :code="FORECAST_CODE" />
      </section>

      <section class="card method-card" v-reveal>
        <div class="label">SHOCK CLASSIFIER</div>
        <h2 class="method-title">Expanding-window retraining, out-of-window scoring</h2>
        <p class="method-body">
          Each commodity has a fixed shock label (served by the API, shown on every card). A fresh
          classifier (a boosting model or an elastic-net logistic model, chosen by training
          out-of-fold PR-AUC) is trained on all data up to December of each year from 2015 onward and
          scored on the following twelve months only. Hyperparameters come from a search on data
          ending December 2014, so no test year overlaps the tuning data. Brent and wheat use
          pre-registered feature sets; gas uses the full strict feature list, narrowed by a
          random-forest importance screen refitted inside every training fold. The decision threshold
          of each window is the (1 - training base rate) quantile of the scores produced before that
          window, and each window's probabilities are Platt-calibrated on its training out-of-fold
          predictions.
        </p>
        <CodeBlock :code="CLF_CODE" />
      </section>

      <section class="card method-card" v-reveal>
        <div class="label">GRANGER CAUSALITY</div>
        <h2 class="method-title">Stationary inputs, both directions</h2>
        <p class="method-body">
          Predictors and the volatility proxy are made stationary before testing, both causal
          directions are run (tension to prices and prices to risk indices), and Benjamini-Hochberg
          is applied within each commodity, channel and direction. Results are on the
          <RouterLink to="/gti" class="link">Global Tension Index page</RouterLink>.
        </p>
        <CodeBlock :code="GRANGER_CODE" />
      </section>

      <section class="card method-card" v-reveal>
        <div class="label">DATA SOURCES</div>
        <h2 class="method-title">Public, refreshed by the pipeline</h2>
        <dl class="sources">
          <div v-for="(ds, i) in dataSources" :key="i" class="data-source-row">
            <dt>{{ ds.label }}</dt>
            <dd>{{ ds.source }}</dd>
          </div>
        </dl>
      </section>
    </div>

    <!-- Forecasting -->
    <section class="card block" v-reveal>
      <SectionHeader title="Forecast Evaluation" subtitle="Expanding-origin walk-forward · MAPE by horizon · MASE (1 = as good as the naive forecast) · 90% interval coverage at h=1 · Diebold-Mariano p vs naive" />
      <figure class="fig block-fig">
        <ForecastPathsChart />
        <figcaption>Rolling one-step-ahead forecasts against the realised price: the month-end start, the ARIMA benchmark with its 90% interval, and the naive (last price) forecast.</figcaption>
      </figure>
      <SkeletonBlock v-if="arimaStore.loading" height="120px" />
      <div v-else-if="arimaStore.error" class="empty">{{ arimaStore.error }}</div>
      <template v-else>
        <div v-for="key in LIT_KEYS" :key="key" class="sub-block">
          <template v-if="walkforwardFor(key)">
            <div class="label sub-title">{{ KEY_TITLES[key] }} · test months {{ walkforwardFor(key)!.holdout }}</div>
            <div class="table-scroll">
              <table class="data-table">
                <thead>
                  <tr><th>Model</th><th class="r">MAPE h=1</th><th class="r">h=3</th><th class="r">h=6</th><th class="r">h=12</th><th class="r">MASE h=1</th><th class="r">h=12</th><th class="r">90% CI cov. h=1</th><th class="r">DM p vs naive (h=1)</th></tr>
                </thead>
                <tbody>
                  <tr v-for="r in walkforwardFor(key)!.rows" :key="r.model" :class="{ 'row-picked': r.family === 'arima' || r.model === 'month_end' }">
                    <td>{{ MODEL_LABEL[r.model] ?? r.model }}</td>
                    <td class="r">{{ fmt1(r.mape[0]) }}%</td><td class="r">{{ fmt1(r.mape[1]) }}%</td><td class="r">{{ fmt1(r.mape[2]) }}%</td><td class="r">{{ fmt1(r.mape[3]) }}%</td>
                    <td class="r">{{ fmt2(r.mase[0]) }}</td><td class="r">{{ fmt2(r.mase[3]) }}</td>
                    <td class="r">{{ r.cov == null ? '-' : (r.cov * 100).toFixed(0) + '%' }}</td>
                    <td class="r">{{ fmtPv(r.dm) }}</td>
                  </tr>
                </tbody>
              </table>
            </div>
          </template>
        </div>
        <p class="note legend-note">
          A MASE near 1 and a Diebold-Mariano p above 0.10 mean a model is not distinguishable from
          the naive forecast.
          <template v-if="monthEndWins.length">
            The month-end start beats it for {{ monthEndWins.join(' and ') }} (p below 0.05).
          </template>
          <template v-if="arimaLevel">ARIMA is level with the random walk for every commodity.</template>
          ARIMAX rows beyond h=1 use realised regressors and are conditional forecasts, not real ones.
        </p>
      </template>
    </section>

    <!-- Classifiers -->
    <section class="card block" v-reveal>
      <SectionHeader title="Shock Classifier Performance" subtitle="Out-of-window months only · 95% block-bootstrap confidence intervals · base rate shown for PR-AUC" />
      <p class="note legend-note">Headline metric: ROC-AUC. Precision, recall and F1 depend on the operating point; a card is flagged when that point is no better than always predicting a shock.</p>
      <figure class="fig block-fig">
        <ClassifierMetricsChart :metrics="arimaStore.classifierMetrics" />
        <figcaption>Out-of-window metrics with 95% block-bootstrap intervals; the dashed line and the ticks mark chance (0.5 for ROC-AUC, the base rate for PR-AUC).</figcaption>
      </figure>
      <SkeletonBlock v-if="arimaStore.loading" height="120px" />
      <template v-else>
        <div v-if="!Object.keys(arimaStore.classifierMetrics).length" class="empty">No classifier data.</div>
        <div v-else class="clf-cards">
          <div v-for="(r, key) in arimaStore.classifierMetrics" :key="key" class="clf-card">
            <div class="clf-card-header">
              <span class="label clf-card-commodity">{{ (key as string).toUpperCase() }} · {{ r.labelRule }}</span>
              <span class="clf-card-meta">{{ r.model }} · threshold {{ r.threshold?.toFixed(2) }} · base rate {{ ((r.baseRate ?? 0) * 100).toFixed(0) }}%</span>
            </div>
            <div class="clf-metrics-row">
              <div v-for="m in METRIC_DEFS.filter(md => isMetricVisible(key as string, md.key))" :key="m.key"
                   class="clf-metric-cell" :class="{ 'clf-metric-hl': isMetricHeadline(key as string, m.key) }">
                <span class="clf-metric-label">{{ m.label }}</span>
                <span class="clf-metric-val">{{ m.format(getMetricValue(r, m.key)) }}<span v-if="isMetricHeadline(key as string, m.key)" class="hl-star">★</span></span>
              </div>
            </div>
            <div v-if="r.degenerate" class="pill pill--attention degenerate">DEGENERATE OPERATING POINT: SCREENING ONLY</div>
            <p class="clf-card-note">{{ metricNote(r) }}</p>

            <!-- Candidate model families (rendered only when the run wrote them) -->
            <div v-if="candidatesFor(key as string)" class="clf-subtable">
              <div class="label">
                Candidates<template v-if="candidatesFor(key as string)!.rule"> · selected by {{ candidatesFor(key as string)!.rule }}</template>
              </div>
              <div class="table-scroll">
                <table class="data-table compact">
                  <thead>
                    <tr><th>Model</th><th class="r">ROC</th><th class="r">PR</th><th class="r">Brier sk.</th><th class="r">Score</th></tr>
                  </thead>
                  <tbody>
                    <tr v-for="c in candidatesFor(key as string)!.rows" :key="c.name" :class="{ 'row-picked': c.selected }">
                      <td>{{ pretty(c.name) }}</td>
                      <td class="r">{{ fmt3(c.roc) }}</td>
                      <td class="r">{{ fmt3(c.pr) }}</td>
                      <td class="r">{{ fmt3(c.brierSkill) }}</td>
                      <td class="r">{{ fmt3(c.score) }}</td>
                    </tr>
                  </tbody>
                </table>
              </div>
              <p v-if="candidatesFor(key as string)!.note" class="clf-card-note">{{ candidatesFor(key as string)!.note }}</p>
            </div>

            <!-- Label-rule variants (direction / two-sided / volatility regime) -->
            <div v-if="variantsFor(key as string).length" class="clf-subtable">
              <div class="label">Label variants</div>
              <div class="table-scroll">
                <table class="data-table compact">
                  <thead>
                    <tr><th>Variant</th><th>Rule</th><th class="r">Pos/mo</th><th class="r">Base</th><th class="r">ROC [95% CI]</th><th class="r">PR</th><th class="r">Brier sk.</th></tr>
                  </thead>
                  <tbody>
                    <tr v-for="v in variantsFor(key as string)" :key="v.name">
                      <td>{{ pretty(v.name) }}</td>
                      <td>{{ v.labelRule ?? '-' }}</td>
                      <td class="r">{{ v.months }}</td>
                      <td class="r">{{ v.baseRate == null ? '-' : (v.baseRate * 100).toFixed(0) + '%' }}</td>
                      <td class="r">{{ fmt3(v.roc) }} <span v-if="v.rocCi" class="ci-dim">{{ ciText(v.rocCi) }}</span></td>
                      <td class="r">{{ fmt3(v.pr) }}</td>
                      <td class="r">{{ fmt3(v.brierSkill) }}</td>
                    </tr>
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        </div>
      </template>
    </section>

    <!-- Ablation (only when the run wrote classifier.ablation) -->
    <section v-if="ablationLoaded" class="card block" v-reveal>
      <SectionHeader
        title="Feature Ablation"
        subtitle="Out-of-window scores for price-only, tension-only and the full feature set · the all vs price delta with its 95% interval"
      />
      <div v-for="key in LIT_KEYS" :key="key" class="sub-block">
        <template v-if="ablationFor(key)">
          <div class="label sub-title">{{ KEY_TITLES[key] }}</div>
          <div class="table-scroll">
            <table class="data-table">
              <thead>
                <tr><th>Feature group</th><th class="r">Features</th><th class="r">PR-AUC</th><th class="r">Brier skill</th><th class="r">ROC-AUC</th></tr>
              </thead>
              <tbody>
                <tr v-for="r in ablationFor(key)!.rows" :key="r.name" :class="{ 'row-picked': r.name === 'all' }">
                  <td>{{ r.label }}</td>
                  <td class="r">{{ r.nFeatures ?? '-' }}</td>
                  <td class="r">{{ fmt3(r.pr) }}</td>
                  <td class="r">{{ fmt3(r.brierSkill) }}</td>
                  <td class="r">{{ fmt3(r.roc) }}</td>
                </tr>
              </tbody>
            </table>
          </div>
          <p class="note legend-note">
            <span class="num">delta PR-AUC (all vs price) {{ signed3(ablationFor(key)!.delta?.value) }} {{ ciText(ablationFor(key)!.delta?.ci95) }}</span>
            · {{ ablationFor(key)!.verdict }}
          </p>
        </template>
      </div>
    </section>

    <!-- Volatility models (only when the run wrote manifest.volatility) -->
    <section v-if="volatilityLoaded" class="card block" v-reveal>
      <SectionHeader
        title="Volatility Models"
        subtitle="QLIKE and CRPS on the out-of-window months · 90% and 50% interval coverage · Diebold-Mariano p against the constant-variance benchmark · the best model by QLIKE is highlighted"
      />
      <div v-for="key in LIT_KEYS" :key="key" class="sub-block">
        <template v-if="volatilityFor(key)">
          <div class="label sub-title">
            {{ KEY_TITLES[key] }}
            <template v-if="volatilityFor(key)!.bestQlike"> · best by QLIKE {{ pretty(volatilityFor(key)!.bestQlike!) }}</template>
            <template v-if="volatilityFor(key)!.bestCrps"> · best by CRPS {{ pretty(volatilityFor(key)!.bestCrps!) }}</template>
          </div>
          <div class="table-scroll">
            <table class="data-table">
              <thead>
                <tr><th>Model</th><th class="r">QLIKE</th><th class="r">CRPS</th><th class="r">90% cov.</th><th class="r">50% cov.</th><th class="r">DM p QLIKE</th><th class="r">DM p CRPS</th></tr>
              </thead>
              <tbody>
                <tr v-for="r in volatilityFor(key)!.rows" :key="r.model" :class="{ 'row-picked': r.best }">
                  <td>{{ pretty(r.model) }}</td>
                  <td class="r">{{ fmt3(r.qlike) }}</td>
                  <td class="r">{{ fmt3(r.crps) }}</td>
                  <td class="r">{{ covPct(r.cov90) }}</td>
                  <td class="r">{{ covPct(r.cov50) }}</td>
                  <td class="r">{{ fmtPv(r.dmQlike) }}</td>
                  <td class="r">{{ fmtPv(r.dmCrps) }}</td>
                </tr>
              </tbody>
            </table>
          </div>
          <p v-if="volatilityFor(key)!.tension" class="note legend-note">
            {{ volatilityFor(key)!.tension }}
          </p>
        </template>
      </div>
    </section>

    <!-- Published reference points -->
    <section class="card block" v-reveal>
      <SectionHeader title="Published reference points (not targets)" />
      <div v-if="!litLoaded" class="empty">No benchmark data.</div>
      <template v-else>
        <div v-for="key in LIT_KEYS" :key="key" class="sub-block ref-block">
          <div class="ref-head">
            <span class="label sub-title">{{ KEY_TITLES[key] }}</span>
            <span v-if="oursFor(key)" class="ours num"><span class="ours-label">Ours, out-of-window:</span> {{ oursFor(key) }}</span>
          </div>
          <div class="table-scroll">
            <table class="data-table compact ref-table">
              <thead>
                <tr><th>Study</th><th>Data and label</th><th>Design</th><th>Reported</th><th>Ours vs reported</th></tr>
              </thead>
              <tbody>
                <tr v-for="r in refsFor(key)" :key="r.cite">
                  <td class="ref-cite">
                    <a v-if="refLink(r)" :href="refLink(r)!" class="link" target="_blank" rel="noopener noreferrer">{{ r.cite }}</a>
                    <span v-else>{{ r.cite }}</span>
                  </td>
                  <td>
                    <span v-if="r.freq">{{ r.freq }}</span>
                    <span v-if="r.label" class="ref-sub">{{ r.label }}</span>
                    <span v-if="r.base_rate != null" class="ref-sub num">base rate {{ (r.base_rate * 100).toFixed(1) }}%</span>
                  </td>
                  <td>{{ r.design ?? r.metric ?? '-' }}</td>
                  <td>
                    <span v-for="m in reportedOf(r)" :key="m.label" class="ref-metric num">{{ m.label }} <strong>{{ m.value }}</strong></span>
                    <span v-if="r.note" class="ref-sub">{{ r.note }}</span>
                  </td>
                  <td class="ref-compare">
                    <span
                      v-for="c in comparisonsFor(key, r)"
                      :key="c.text"
                      class="pill num"
                      :class="{ 'pill--good': c.good }"
                      :title="c.note || undefined"
                    >{{ c.text }}</span>
                    <span v-if="!comparisonsFor(key, r).length" class="ref-sub">different metric</span>
                  </td>
                </tr>
              </tbody>
            </table>
          </div>
        </div>

        <div v-if="litBench.notComparable?.length" class="sub-block">
          <div class="label sub-title">Not comparable</div>
          <ul class="not-comparable">
            <li v-for="n in litBench.notComparable" :key="n.cite">
              <strong>{{ n.cite }}</strong>
              <template v-if="n.roc_auc != null"> (ROC-AUC {{ num3(n.roc_auc) }})</template>: {{ n.why }}
            </li>
          </ul>
        </div>

        <div class="ref-foot">
          <p v-if="litBench.howToRead">{{ litBench.howToRead }}</p>
          <p v-if="litBench.compareRule">{{ litBench.compareRule }}</p>
          <p v-if="litBench.chanceLevels">
            Chance level: ROC-AUC {{ litBench.chanceLevels.roc_auc ?? 0.5 }}; PR-AUC {{ litBench.chanceLevels.pr_auc }}.
          </p>
          <p v-if="litBench.sourceOfTruth" class="muted">{{ litBench.sourceOfTruth }}</p>
        </div>
      </template>
    </section>
  </div>
</template>

<style scoped>
  .animate-fade-up > * + * {
    margin-top: var(--s-5);
  }
  .grid-2 {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: var(--s-5);
  }
  .block {
    padding: var(--s-6);
  }

  /* Method cards */
  .method-card {
    display: flex;
    flex-direction: column;
  }
  .method-title {
    margin: var(--s-3) 0 var(--s-3);
    font-size: var(--fs-lg);
    font-weight: 700;
    line-height: 1.25;
    color: var(--ink);
  }
  .method-body {
    font-size: var(--fs-base);
    line-height: 1.7;
    color: var(--ink-2);
    max-width: 78ch;
  }
  .sources {
    margin: var(--s-2) 0 0;
  }
  .data-source-row {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    gap: var(--s-4);
    padding: 10px 0;
    border-bottom: 1px solid var(--line);
    font-size: var(--fs-sm);
  }
  .data-source-row:last-child {
    border-bottom: none;
  }
  .data-source-row dt {
    color: var(--ink);
    min-width: 0;
  }
  .data-source-row dd {
    margin: 0;
    max-width: 50%;
    color: var(--ink-3);
    text-align: right;
  }

  .banner {
    margin: var(--s-4) 0 var(--s-5);
    max-width: 120ch;
  }
  .block-fig {
    margin-bottom: var(--s-6);
  }

  /* Granger verdict tiles: the story at a glance */
  .verdicts {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(min(100%, 260px), 1fr));
    gap: var(--s-3);
    margin-top: var(--s-5);
  }
  .verdict {
    padding: var(--s-4) var(--s-5) var(--s-5);
    border: 1px solid var(--line-2);
    border-radius: var(--r-md);
    background: var(--surface);
  }
  .verdict-num {
    display: flex;
    align-items: baseline;
    gap: 6px;
    font-family: var(--font-display);
    font-size: clamp(44px, 3.6vw, 60px);
    font-weight: 600;
    letter-spacing: -0.04em;
    line-height: 1;
    color: var(--ink);
    font-variant-numeric: tabular-nums lining-nums;
  }
  .verdict-of {
    font-size: 0.42em;
    font-weight: 500;
    letter-spacing: -0.01em;
    color: var(--ink-3);
  }
  .verdict-title {
    margin-top: var(--s-3);
    font-family: var(--font-display);
    font-size: var(--fs-md);
    font-weight: 700;
    color: var(--ink);
  }
  .verdict-detail {
    margin-top: 4px;
    font-size: var(--fs-sm);
    line-height: 1.5;
    color: var(--ink-2);
  }
  .verdict--good {
    background: var(--good-tint);
    border-color: var(--good-line);
  }
  .verdict--good .verdict-num,
  .verdict--good .verdict-title {
    color: var(--good-ink);
  }
  .verdict--muted {
    background: var(--surface-2);
    border-color: var(--line);
  }
  .verdict--muted .verdict-num {
    color: var(--ink-3);
  }
  .verdict--muted .verdict-title {
    color: var(--ink-2);
  }
  .granger-sentence {
    margin-top: var(--s-4);
    margin-bottom: var(--s-6);
    max-width: 90ch;
    font-family: var(--font-display);
    font-size: var(--fs-md);
    font-weight: 600;
    line-height: 1.5;
    color: var(--ink);
  }
  .fig-title {
    font-family: var(--font-display);
    font-size: var(--fs-sm);
    font-weight: 700;
    color: var(--ink);
    margin-bottom: var(--s-2);
  }

  /* All tests: closed by default */
  .all-tests {
    border-top: 1px solid var(--line-2);
    padding-top: var(--s-3);
  }
  .all-tests summary {
    display: inline-flex;
    align-items: center;
    gap: var(--s-2);
    padding: 6px 12px;
    border: 1px solid var(--line-2);
    border-radius: var(--r-sm);
    font-size: var(--fs-sm);
    font-weight: 600;
    color: var(--ink);
    cursor: pointer;
    list-style: none;
  }
  .all-tests summary::-webkit-details-marker {
    display: none;
  }
  .all-tests summary::before {
    content: '+';
    font-weight: 700;
    color: var(--ink-3);
  }
  .all-tests[open] summary::before {
    content: '−';
  }
  .all-tests summary:hover {
    border-color: var(--ink);
  }
  .table-filters {
    display: flex;
    flex-wrap: wrap;
    gap: var(--s-2) var(--s-6);
    margin: var(--s-4) 0 var(--s-2);
  }

  .data-table td.r,
  .data-table th.r {
    text-align: right;
  }
  .data-table.compact th,
  .data-table.compact td {
    padding-top: 6px;
    padding-bottom: 6px;
    font-size: var(--fs-xs);
  }
  .row-picked td {
    color: var(--ink);
    font-weight: 700;
  }
  .ci-dim {
    color: var(--ink-3);
    font-size: var(--fs-xs);
  }

  .sub-block + .sub-block {
    margin-top: var(--s-5);
  }
  .sub-title {
    margin-bottom: var(--s-2);
    color: var(--ink);
  }
  .legend-note {
    margin-top: var(--s-4);
    max-width: 120ch;
  }

  /* Classifier performance cards */
  .clf-cards {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(min(100%, 380px), 1fr));
    gap: var(--s-4);
    margin-top: var(--s-5);
  }
  .clf-card {
    min-width: 0;
    padding: var(--s-4) var(--s-5);
    border: 1px solid var(--line);
    border-radius: var(--r-md);
    background: var(--surface-2);
  }
  .clf-card-header {
    display: flex;
    flex-direction: column;
    gap: 4px;
    margin-bottom: var(--s-3);
  }
  .clf-card-commodity {
    color: var(--ink);
  }
  .clf-card-meta {
    font-size: var(--fs-xs);
    color: var(--ink-3);
  }
  .clf-metrics-row {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(84px, 1fr));
    gap: var(--s-2);
    margin-bottom: var(--s-3);
  }
  .clf-metric-cell {
    display: flex;
    flex-direction: column;
    gap: 4px;
    padding: var(--s-2) var(--s-3);
    border: 1px solid var(--line);
    border-radius: var(--r-sm);
    background: var(--surface);
  }
  .clf-metric-cell.clf-metric-hl {
    border-color: var(--ink);
  }
  .clf-metric-label {
    font-size: 10px;
    font-weight: 700;
    letter-spacing: var(--tracking-label);
    text-transform: uppercase;
    color: var(--ink-3);
  }
  .clf-metric-val {
    font-family: var(--font-display);
    font-size: var(--fs-md);
    font-weight: 600;
    color: var(--ink);
    font-variant-numeric: tabular-nums;
  }
  .hl-star {
    font-size: 10px;
    color: var(--accent);
    margin-left: 3px;
    vertical-align: super;
  }
  .degenerate {
    margin-bottom: var(--s-2);
    white-space: normal;
    height: auto;
    min-height: 20px;
  }
  .clf-card-note {
    font-size: var(--fs-xs);
    color: var(--ink-2);
    line-height: 1.6;
  }
  .clf-subtable {
    margin-top: var(--s-4);
    padding-top: var(--s-3);
    border-top: 1px solid var(--line-2);
  }

  /* Published reference points */
  .ref-head {
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    gap: var(--s-2) var(--s-5);
    flex-wrap: wrap;
    margin-bottom: var(--s-2);
  }
  .ours {
    font-size: var(--fs-sm);
    font-weight: 600;
    color: var(--ink);
  }
  .ours-label {
    font-weight: 400;
    color: var(--ink-3);
  }
  .ref-table td {
    vertical-align: top;
  }
  .ref-cite {
    min-width: 220px;
    max-width: 320px;
  }
  .ref-sub {
    display: block;
    color: var(--ink-3);
  }
  .ref-metric {
    display: inline-block;
    margin-right: var(--s-3);
    white-space: nowrap;
  }
  .ref-metric strong {
    color: var(--ink);
  }
  .ref-compare {
    min-width: 200px;
  }
  .ref-compare .pill {
    display: flex;
    width: max-content;
    max-width: 100%;
    text-transform: none;
    letter-spacing: 0.01em;
    font-size: var(--fs-2xs);
    cursor: default;
  }
  .ref-compare .pill + .pill {
    margin-top: 4px;
  }
  .not-comparable {
    margin: 0;
    padding-left: var(--s-4);
    font-size: var(--fs-sm);
    line-height: 1.6;
    color: var(--ink-2);
  }
  .not-comparable li + li {
    margin-top: 4px;
  }
  .ref-foot {
    margin-top: var(--s-5);
    padding-top: var(--s-3);
    border-top: 1px solid var(--line);
    font-size: var(--fs-sm);
    line-height: 1.6;
    color: var(--ink-2);
    max-width: 120ch;
  }
  .ref-foot p + p {
    margin-top: 4px;
  }

  @media (max-width: 1279px) {
    .grid-2 {
      grid-template-columns: 1fr;
    }
  }
</style>
