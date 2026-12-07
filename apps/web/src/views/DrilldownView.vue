<script setup lang="ts">
  import { computed, ref, watch, onMounted } from 'vue'
  import CountUp from '@/components/shared/CountUp.vue'
  import { useRoute, useRouter } from 'vue-router'
  import { ChevronLeft } from '@lucide/vue'
  import { usePredictionStore } from '@/stores/prediction'
  import { useEventsStore } from '@/stores/events'
  import { useMetadataStore } from '@/stores/metadata'
  import { COMMODITIES } from '@/lib/constants'
  import {
    fetchForecastEvaluation,
    fetchForecastSeries,
    fetchShapImportance,
    fetchShockHistory,
    type ForecastEvaluation,
    type ForecastSeriesPoint,
    type ShockHistoryRow,
  } from '@/api/arima'
  import { monthLabel, toTime } from '@/composables/useChartDefaults'
  import type { CommodityKey } from '@/types/commodity'
  import type { FeatureImportanceItem } from '@/types/prediction'
  import PageHeader from '@/components/layout/PageHeader.vue'
  import SectionHeader from '@/components/shared/SectionHeader.vue'
  import SkeletonBlock from '@/components/shared/SkeletonBlock.vue'
  import ForecastChart from '@/components/charts/ForecastChart.vue'
  import ArcGauge from '@/components/charts/ArcGauge.vue'
  import FeatureImportanceChart from '@/components/charts/FeatureImportanceChart.vue'
  import ShockHistoryChart from '@/components/charts/ShockHistoryChart.vue'
  import EventRecord from '@/components/drilldown/EventRecord.vue'
  import PriceScenarios from '@/components/commodity/PriceScenarios.vue'

  const route = useRoute()
  const router = useRouter()
  const predStore = usePredictionStore()
  const eventsStore = useEventsStore()
  const metaStore = useMetadataStore()

  const pageLoading = ref(true)
  const pageError = ref<string | null>(null)
  const showArima = ref(false)

  const tabs: CommodityKey[] = ['oil', 'wheat', 'gas']
  const SHORT: Record<CommodityKey, string> = { oil: 'Brent', wheat: 'Wheat', gas: 'Natural gas' }
  const activeKey = computed<CommodityKey>(() => {
    const p = route.params.commodity
    const k = Array.isArray(p) ? p[0] : p
    return tabs.find(t => t === k) ?? 'oil'
  })
  const activeCfg = computed(() => COMMODITIES[activeKey.value])
  const basePrediction = computed(() => predStore.predictions[activeKey.value])
  const meta = computed(() => metaStore.getForCommodity(activeKey.value))
  const forecastMeta = computed(() => basePrediction.value?.forecast)

  const pct = (v: number, d = 1) => `${(v * 100).toFixed(d)}%`
  const money = (v: number) => `$${v.toFixed(v >= 200 ? 0 : 2)}`

  // Signal tier from the out-of-window ROC-AUC and its 95% CI:
  // strong = AUC >= 0.80 and CI lower > 0.60; moderate = AUC >= 0.65 and CI lower > 0.50; else weak.
  const reliability = computed(() => {
    const m = meta.value
    if (!m) return null
    const auc = m.clf_auc_reported
    const lo = m.clf_roc_ci95?.[0] ?? 0
    const tier = auc >= 0.8 && lo > 0.6 ? 'strong' : auc >= 0.65 && lo > 0.5 ? 'moderate' : 'weak'
    const ci = m.clf_roc_ci95 ? ` [${m.clf_roc_ci95[0].toFixed(2)}, ${m.clf_roc_ci95[1].toFixed(2)}]` : ''
    const n = m.clf_oow_months != null ? ` · ${m.clf_oow_positives ?? '?'}/${m.clf_oow_months} shock months` : ''
    return {
      cls: tier === 'strong' ? 'pill--good' : tier === 'weak' ? 'pill--attention' : '',
      text: `${tier.toUpperCase()} SIGNAL · ${m.clf_type} · ROC ${auc.toFixed(3)}${ci}${n}`,
    }
  })

  // ── Served data, cached per commodity ─────────────────────────────────────
  const monthEnd = ref<Partial<Record<CommodityKey, ForecastSeriesPoint[]>>>({})
  const history = ref<Partial<Record<CommodityKey, ShockHistoryRow[]>>>({})
  const importance = ref<Partial<Record<CommodityKey, FeatureImportanceItem[]>>>({})
  const evaluation = ref<ForecastEvaluation | null>(null)

  const FEATURE_LABELS: Record<string, string> = {
    me_gap_last: 'Last month-end vs month average',
    me_gap_last5: 'Last 5 closes vs month average',
    me_intramonth_vol: 'Volatility within last month',
    momentum_1m: 'Last month return',
    momentum_3m: '3-month return',
    momentum_6m: '6-month return',
    rolling_volatility_3m: '3-month volatility',
    rolling_vol_3m: '3-month volatility',
    rolling_vol_6m: '6-month volatility',
    price_zscore: 'Price vs its recent range',
    return_lag12: 'Return a year ago',
    yoy_return: 'Year-on-year return',
    inventory_chg_1m: 'US crude inventory change',
    inventory_seasonal_surprise: 'US crude inventory vs season',
    vix_lag1: 'VIX (equity volatility)',
    gpr_lag1: 'Geopolitical risk index',
    gprt_lag1: 'Geopolitical threats index',
    gpr_spike: 'Geopolitical risk spike',
    gprc_gulf_lag1: 'Gulf producers geopolitical risk',
    gprc_blacksea_lag1: 'Black Sea geopolitical risk',
    gepu_lag2: 'Global economic policy uncertainty',
    enso_lag1: 'El Nino index',
    enso_lag6: 'El Nino index, 6 months back',
    fao_cereals_pct1m: 'FAO cereal prices, 1-month change',
  }

  function load<T>(store: { value: Partial<Record<CommodityKey, T>> }, key: CommodityKey, get: () => Promise<T>, empty: T) {
    if (key in store.value) return
    get()
      .catch(() => empty)
      .then(v => (store.value = { ...store.value, [key]: v }))
  }

  watch(
    activeKey,
    async key => {
      showArima.value = false
      load(monthEnd, key, () => fetchForecastSeries(key).then(s => s.monthEndSeries ?? []), [])
      load(history, key, () => fetchShockHistory(key), [])
      load(
        importance,
        key,
        () =>
          fetchShapImportance(key).then(rows =>
            rows
              .filter(r => r.permutationImportance > 0)
              .sort((a, b) => b.permutationImportance - a.permutationImportance)
              .slice(0, 8)
              .map(r => ({
                feature: r.feature,
                label: FEATURE_LABELS[r.feature] ?? r.label,
                importance: r.permutationImportance,
                color: '',
                evaluatedOn: r.evaluatedOn,
              }))
          ),
        []
      )
      pageLoading.value = true
      pageError.value = null
      try {
        await predStore.setActiveCommodity(key)
      } catch (err) {
        pageError.value = err instanceof Error ? err.message : 'Failed to load commodity data.'
      } finally {
        pageLoading.value = false
      }
    },
    { immediate: true }
  )

  onMounted(() => {
    fetchForecastEvaluation()
      .then(e => (evaluation.value = e))
      .catch(() => (evaluation.value = null))
    metaStore.fetchAll()
    eventsStore.fetchAllEvents().catch(() => {})
  })

  const activeMonthEnd = computed(() => monthEnd.value[activeKey.value] ?? [])
  const rows = computed(() => history.value[activeKey.value] ?? [])
  const features = computed(() => importance.value[activeKey.value] ?? [])
  const labelRule = computed(() => meta.value?.label ?? basePrediction.value?.modelInfo?.label ?? 'monthly price shock')
  const arimaName = computed(() => forecastMeta.value?.model ?? meta.value?.forecast_model ?? 'ARIMA')

  // ── Headline: month-end forecast for next month, latest calibrated shock probability ──
  const next = computed(() => activeMonthEnd.value[0] ?? null)
  const latest = computed(() => rows.value[rows.value.length - 1] ?? null)
  const nextLabel = computed(() => (next.value ? monthLabel(toTime(next.value.date)) : ''))
  const latestLabel = computed(() => (latest.value ? monthLabel(toTime(latest.value.month)) : ''))

  // ── Gauge context ─────────────────────────────────────────────────────────
  const baseRate = computed(() => meta.value?.clf_base_rate ?? null)
  const multiple = computed(() =>
    latest.value && baseRate.value ? latest.value.shockProb / baseRate.value : null
  )
  const flagged = computed(() => !!latest.value && latest.value.shockProb >= latest.value.threshold)
  const record = computed(() => {
    const scored = rows.value.filter(r => r.probSource !== 'in_sample')
    const hi = scored.filter(r => r.shockProb >= r.threshold)
    return { months: scored.length, flagged: hi.length, followed: hi.filter(r => r.actualShock === 1).length }
  })

  // ── Forecast caption (walk-forward, from the manifest via the API) ─────────
  const monthEndH1 = computed(() => {
    const byHoldout = evaluation.value?.[activeKey.value]
    const name = byHoldout ? Object.keys(byHoldout).find(h => h.startsWith('walkforward')) : undefined
    const models = name ? byHoldout![name]!.models : null
    const me = models?.['month_end']?.byHorizon['1']
    const nv = models?.['naive']?.byHorizon['1']
    if (me?.mape == null || nv?.mape == null) return null
    return { mape: me.mape, naive: nv.mape, dm: me.dm_p_vs_naive ?? null }
  })
  const fmtP = (p: number) => (p < 0.001 ? '<0.001' : p < 0.1 ? p.toFixed(3) : p.toFixed(2))
  // Lower error alone is not called better unless Diebold-Mariano p < 0.10
  const monthEndVerdict = computed(() => {
    const m = monthEndH1.value
    if (!m) return ''
    if (m.mape >= m.naive) return 'does not beat the naive forecast'
    return m.dm != null && m.dm < 0.1
      ? 'beats the naive forecast'
      : 'has the lower error, but the gap is not significant at 0.10'
  })
  const arimaH1 = computed(() => {
    const m = meta.value
    if (m?.forecast_h1_mape == null || m.forecast_h1_naive_mape == null) return null
    return { mape: m.forecast_h1_mape, naive: m.forecast_h1_naive_mape, dm: m.forecast_h1_dm_p_vs_naive ?? null }
  })

  function switchCommodity(key: CommodityKey) {
    router.replace(`/drilldown/${key}`)
  }
</script>

<template>
  <div class="animate-fade-up">
    <PageHeader eyebrow="COMMODITY DRILL-DOWN" :title="activeCfg.name">
      <template #default>
        <div class="tabs" role="tablist" aria-label="Commodity">
          <button
            v-for="t in tabs"
            :key="t"
            class="tab"
            role="tab"
            :aria-selected="activeKey === t"
            @click="switchCommodity(t)"
          >
            {{ COMMODITIES[t].name.split(' ')[0] }}
          </button>
        </div>
      </template>
    </PageHeader>

    <div class="meta-row">
      <button class="btn" @click="router.push('/')">
        <ChevronLeft :size="14" :stroke-width="2" aria-hidden="true" />
        Back
      </button>
      <span v-if="reliability" class="pill rel-badge" :class="reliability.cls">{{ reliability.text }}</span>
    </div>

    <!-- Headline -->
    <section class="card headline" v-reveal>
      <p class="label">{{ SHORT[activeKey] }} outlook</p>
      <SkeletonBlock v-if="!next && !latest" height="40px" />
      <h2 v-else class="headline-line">
        <template v-if="next">
          {{ nextLabel }}: {{ SHORT[activeKey] }} {{ money(next.point) }}
          <span v-if="next.ci_lower != null && next.ci_upper != null" class="headline-range">
            (90% range {{ money(next.ci_lower) }} to {{ money(next.ci_upper) }})</span
          ><template v-if="latest">, </template>
        </template>
        <template v-if="latest">shock risk {{ pct(latest.shockProb, 0) }}</template>
      </h2>
      <p v-if="latest" class="headline-sub">
        The price is the month-end forecast: last month's closing daily price carried forward.
        Shock risk is the calibrated probability for the latest scored month ({{ latestLabel }}).
      </p>
    </section>

    <div class="grid-main">
      <section class="card" v-reveal>
        <div class="card-head">
          <SectionHeader
            title="Month-end forecast"
            :subtitle="`12 months of history, then the month-end forecast with its 90% interval${next ? ' from ' + nextLabel : ''}`"
          />
          <button
            v-if="activeMonthEnd.length"
            class="btn"
            :aria-pressed="showArima"
            :class="{ 'btn--on': showArima }"
            @click="showArima = !showArima"
          >
            {{ showArima ? 'Hide' : 'Show' }} ARIMA
          </button>
        </div>
        <div class="legend-row" aria-hidden="true">
          <span class="legend-item"><span class="lline" :style="{ background: activeCfg.color }" />Historical</span>
          <template v-if="activeMonthEnd.length">
            <span class="legend-item"><span class="lline dash" :style="{ color: activeCfg.color }" />Month-end forecast</span>
            <span class="legend-item"><span class="lband" :style="{ background: activeCfg.color }" />Month-end 90%</span>
          </template>
          <template v-if="showArima || !activeMonthEnd.length">
            <span class="legend-item"><span class="lline dash" style="color: var(--ink-2)" />ARIMA</span>
            <span class="legend-item"><span class="lband" style="background: var(--ink-2)" />ARIMA 90%</span>
          </template>
        </div>
        <SkeletonBlock v-if="pageLoading && !basePrediction" height="300px" />
        <div v-else-if="!basePrediction" class="empty">{{ pageError ?? 'Forecast unavailable.' }}</div>
        <ForecastChart
          v-else
          :forecast="basePrediction.forecast"
          :color="activeCfg.color"
          :month-end="activeMonthEnd"
          :show-arima="showArima"
        />
        <p class="note card-note">
          <template v-if="monthEndH1">
            In walk-forward evaluation the month-end forecast {{ monthEndVerdict }}: its one-month-ahead MAPE is
            {{ monthEndH1.mape.toFixed(1) }}% against {{ monthEndH1.naive.toFixed(1) }}% for the naive forecast<template
              v-if="monthEndH1.dm != null"
            > (Diebold-Mariano p {{ fmtP(monthEndH1.dm) }})</template>.
          </template>
          <template v-if="arimaH1">
            {{ arimaName }} projects from price history alone: its one-month-ahead MAPE is {{ arimaH1.mape.toFixed(1) }}%
            against {{ arimaH1.naive.toFixed(1) }}% for naive<template v-if="arimaH1.dm != null"> (p {{ fmtP(arimaH1.dm) }})</template>,
            no significant skill over a random walk.
          </template>
          <RouterLink to="/about" class="link">Method and evidence</RouterLink>
        </p>
      </section>

      <section class="card gauge-card" v-reveal>
        <div class="card-head">
          <SectionHeader
            title="Shock probability"
            :subtitle="`${labelRule}, latest scored month${latestLabel ? ' (' + latestLabel + ')' : ''}`"
          />
          <span class="label model-tag">{{ meta?.clf_type ?? 'ML MODEL' }}</span>
        </div>
        <div class="gauge-body">
          <SkeletonBlock v-if="!latest && !rows.length" width="260px" height="150px" />
          <div v-else-if="!latest" class="empty">Shock probabilities unavailable.</div>
          <template v-else>
            <ArcGauge
              :value="latest.shockProb * 100"
              :display="pct(latest.shockProb, 0)"
              :thresholds="[latest.threshold * 100]"
              :aria-label="`Shock probability ${pct(latest.shockProb, 0)}, decision threshold ${pct(latest.threshold, 0)}`"
            >
              <span class="pill" :class="flagged ? 'pill--attention' : 'pill--plain'">
                {{ flagged ? 'Flagged high' : 'Below threshold' }}
              </span>
            </ArcGauge>
            <dl class="ctx">
              <div v-if="multiple != null && baseRate != null" class="ctx-row">
                <dt class="label">Against normal</dt>
                <dd>
                  <span class="ctx-big num"><CountUp :text="`${multiple.toFixed(1)}x`" /></span>
                  <span class="ctx-sub">the normal rate: {{ pct(baseRate) }} of training months had a shock</span>
                </dd>
              </div>
              <div class="ctx-row">
                <dt class="label">Out-of-window record</dt>
                <dd>
                  <span class="ctx-big num">{{ record.followed }} of {{ record.flagged }}</span>
                  <span class="ctx-sub">
                    flagged high {{ record.flagged }} times in {{ record.months }} months; a shock followed
                    {{ record.followed }} times (threshold {{ pct(latest.threshold, 0) }})
                  </span>
                </dd>
              </div>
            </dl>
            <p v-if="latest.featuresComplete === false" class="scoring-line">
              Conflict features are carried forward past {{ meta?.feature_coverage_end?.slice(0, 7) ?? 'their last release' }}.
            </p>
          </template>
        </div>
      </section>
    </div>

    <PriceScenarios :commodity="activeKey" />

    <section class="card" v-reveal>
      <SectionHeader
        title="Past record"
        subtitle="Monthly shock probability against the months a shock happened, then each historical event window."
      />
      <div class="record-chart"><ShockHistoryChart :commodity="activeKey" /></div>
      <SkeletonBlock v-if="eventsStore.loading" height="160px" />
      <EventRecord v-else-if="eventsStore.events.length" :events="eventsStore.events" :rows="rows" :commodity="activeKey" />
    </section>

    <section v-if="features.length" class="card" v-reveal>
      <SectionHeader
        :title="`What drives the ${activeCfg.name} score`"
        :subtitle="`${meta?.clf_type ?? 'Classifier'}: permutation importance on out-of-window rows, averaged over the rolling windows`"
      />
      <div class="fi-chart"><FeatureImportanceChart :items="features" /></div>
    </section>
  </div>
</template>

<style scoped>
  .animate-fade-up > * + * {
    margin-top: var(--s-5);
  }

  .meta-row {
    display: flex;
    align-items: center;
    gap: var(--s-3);
    flex-wrap: wrap;
    margin-top: calc(var(--s-3) * -1);
  }
  .rel-badge {
    height: auto;
    min-height: 22px;
    max-width: 100%;
    white-space: normal;
    overflow-wrap: anywhere;
    line-height: 1.4;
    padding-top: 3px;
    padding-bottom: 3px;
  }

  /* Headline */
  .headline-line {
    margin-top: var(--s-3);
    font-family: var(--font-display);
    font-size: clamp(24px, 3.4vw, 40px);
    font-weight: 300;
    letter-spacing: -0.03em;
    line-height: 1.15;
    color: var(--ink);
    font-variant-numeric: tabular-nums lining-nums;
    overflow-wrap: anywhere;
  }
  .headline-range {
    color: var(--ink-2);
  }
  .headline-sub {
    margin-top: var(--s-3);
    max-width: 90ch;
    font-size: var(--fs-sm);
    line-height: 1.55;
    color: var(--ink-2);
  }

  .grid-main {
    display: grid;
    grid-template-columns: minmax(0, 7fr) minmax(0, 5fr);
    gap: var(--s-5);
  }

  .btn--on {
    background: var(--ink);
    border-color: var(--ink);
    color: var(--surface);
  }
  .legend-row {
    display: flex;
    gap: var(--s-4);
    flex-wrap: wrap;
    margin-bottom: var(--s-3);
    font-size: var(--fs-xs);
    color: var(--ink-2);
  }
  .legend-item {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    white-space: nowrap;
  }
  .lline {
    display: inline-block;
    width: 16px;
    height: 2px;
    border-radius: 1px;
  }
  .lline.dash {
    background: repeating-linear-gradient(90deg, currentColor 0 4px, transparent 4px 7px) !important;
  }
  .lband {
    display: inline-block;
    width: 14px;
    height: 10px;
    border-radius: 2px;
    opacity: 0.22;
  }
  .card-note {
    margin-top: var(--s-4);
    max-width: none;
  }

  /* Gauge card */
  .gauge-card {
    display: flex;
    flex-direction: column;
  }
  .model-tag {
    white-space: nowrap;
    padding-top: 4px;
  }
  .gauge-body {
    flex: 1;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    gap: var(--s-4);
    min-width: 0;
  }
  .ctx {
    width: 100%;
  }
  .ctx-row {
    padding: var(--s-3) 0;
    border-top: 1px solid var(--line);
  }
  .ctx-row dd {
    display: flex;
    align-items: baseline;
    gap: var(--s-3);
    margin-top: 4px;
  }
  .ctx-big {
    flex-shrink: 0;
    font-family: var(--font-display);
    font-size: var(--fs-xl);
    font-weight: 500;
    letter-spacing: -0.03em;
    color: var(--ink);
  }
  .ctx-sub {
    min-width: 0;
    font-size: var(--fs-xs);
    line-height: 1.5;
    color: var(--ink-2);
  }
  .scoring-line {
    font-size: var(--fs-xs);
    line-height: 1.5;
    color: var(--ink-3);
    text-align: center;
  }

  .record-chart {
    margin: var(--s-4) 0 var(--s-5);
  }
  .fi-chart {
    margin-top: var(--s-3);
    max-width: 1100px;
  }

  @media (max-width: 1279px) {
    .grid-main {
      grid-template-columns: minmax(0, 1fr);
    }
  }
</style>
