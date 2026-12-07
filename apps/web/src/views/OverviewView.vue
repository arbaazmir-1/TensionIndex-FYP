<script setup lang="ts">
  import { computed, onMounted, ref } from 'vue'
  import { useCommodityStore } from '@/stores/commodity'
  import { useArimaStore } from '@/stores/arima'
  import {
    fetchForecastSeries,
    fetchLiteratureBenchmarks,
    fetchShockHistory,
    type ForecastSeries,
    type LiteratureBenchmarks,
    type ShockHistoryRow,
  } from '@/api/arima'
  import { COMMODITY_DISPLAY_TO_KEY } from '@/config/commodityMetricVisibility'
  import PageHeader from '@/components/layout/PageHeader.vue'
  import SectionHeader from '@/components/shared/SectionHeader.vue'
  import SkeletonBlock from '@/components/shared/SkeletonBlock.vue'
  import CommodityCard from '@/components/commodity/CommodityCard.vue'
  import ResearchHeadline from '@/components/overview/ResearchHeadline.vue'
  import ShockHistoryChart from '@/components/charts/ShockHistoryChart.vue'
  import type { CommodityKey } from '@/types/commodity'

  const KEYS: CommodityKey[] = ['oil', 'wheat', 'gas']

  const commodityStore = useCommodityStore()
  const arimaStore = useArimaStore()

  const loading = ref(true)
  const rows = ref<Partial<Record<CommodityKey, ShockHistoryRow[]>>>({})
  const forecasts = ref<Partial<Record<CommodityKey, ForecastSeries>>>({})
  const lit = ref<LiteratureBenchmarks>({})

  onMounted(async () => {
    await Promise.allSettled([
      commodityStore.fetchSummaries(),
      commodityStore.fetchAllTimeSeries(),
      arimaStore.fetchAll(),
      fetchLiteratureBenchmarks().then(v => (lit.value = v)),
      ...KEYS.map(k => fetchShockHistory(k).then(v => (rows.value[k] = v))),
      ...KEYS.map(k => fetchForecastSeries(k).then(v => (forecasts.value[k] = v))),
    ])
    loading.value = false
  })

  // Same-metric reference points only: ROC-AUC, F1, one-step ARIMA MAPE (lower is better).
  const ours = (key: string, metric: string): number | null => {
    const m = arimaStore.classifierMetrics[key]
    if (metric === 'roc_auc') return m?.testRoc ?? null
    if (metric === 'f1') return m?.testF1 ?? null
    if (metric === 'arima_mape_h1')
      return arimaStore.arimaMetrics.find(r => COMMODITY_DISPLAY_TO_KEY[r.commodity] === key)?.mape ?? null
    return null
  }
  const reference = computed(() => {
    let won = 0
    let compared = 0
    for (const k of KEYS) {
      for (const r of lit.value.references?.[k] ?? []) {
        for (const c of r.compare ?? []) {
          const v = ours(k, c.metric)
          if (v == null) continue
          compared++
          if (c.lower_is_better ? v < c.value : v > c.value) won++
        }
      }
    }
    return { won, compared }
  })

  const summaryFor = (k: CommodityKey) => commodityStore.summaries.find(s => s.key === k)
  const historyFor = (k: CommodityKey) => commodityStore.timeSeries.find(s => s.key === k)
</script>

<template>
  <div class="animate-fade-up">
    <PageHeader eyebrow="TensionIndex · Commodity shock research" title="Overview" />

    <SkeletonBlock v-if="loading && !arimaStore.manifest.commodities" height="360px" />
    <ResearchHeadline
      v-else
      :metrics="arimaStore.classifierMetrics"
      :manifest="arimaStore.manifest"
      :won="reference.won"
      :compared="reference.compared"
    />

    <section aria-label="Commodities">
      <SectionHeader
        title="Where each commodity stands"
        subtitle="Shock risk is the latest classifier probability as a multiple of the normal rate. The forecast is the month-end start with its 90% range."
      />
      <div class="cards">
        <template v-if="loading">
          <SkeletonBlock v-for="i in 3" :key="i" height="460px" />
        </template>
        <CommodityCard
          v-for="k in KEYS"
          v-else
          :key="k"
          :commodity="k"
          :summary="summaryFor(k)"
          :history="historyFor(k)"
          :rows="rows[k]"
          :base-rate="arimaStore.classifierMetrics[k]?.baseRate"
          :forecast="forecasts[k]?.monthEndSeries?.[0]"
          :last-obs="forecasts[k]?.lastObs"
        />
      </div>
    </section>

    <section class="card block" aria-label="Shock history" v-reveal>
      <SectionHeader
        title="Shock history, 2015 to 2026"
        subtitle="Predicted shock probability against the alert threshold, with the months a shock actually happened."
      />
      <p class="note how">
        How to read this: a month is an alert when the line sits above the step line (the threshold).
        Red dots mark actual shock months. Coloured segments were scored by a model that had not seen
        the month; grey is fitted history.
      </p>
      <ShockHistoryChart since="2015-01-01" />
    </section>

    <RouterLink to="/gti" class="card gti-link lift" v-reveal>
      <span class="label">What we measured</span>
      <span class="gti-title">Global Tension Index</span>
      <span class="gti-sub">What the monthly global conflict and disaster index measures from 2018, and why markets move before it.</span>
      <span class="gti-go" aria-hidden="true">→</span>
    </RouterLink>
  </div>
</template>

<style scoped>
  .animate-fade-up > * + * {
    margin-top: var(--s-6);
  }
  .cards {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: var(--s-4);
    margin-top: var(--s-4);
  }
  .block {
    padding: var(--s-6);
  }
  .how {
    margin: var(--s-4) 0;
  }
  .gti-link {
    display: grid;
    grid-template-columns: minmax(0, 1fr) auto;
    gap: var(--s-1) var(--s-4);
    text-decoration: none;
    color: var(--ink);
  }
  .gti-title {
    font-family: var(--font-display);
    font-size: var(--fs-lg);
    font-weight: 700;
    letter-spacing: -0.015em;
  }
  .gti-sub {
    font-size: var(--fs-sm);
    color: var(--ink-2);
  }
  .gti-go {
    grid-column: 2;
    grid-row: 1 / span 3;
    align-self: center;
    font-size: var(--fs-xl);
  }

  @media (max-width: 1199px) {
    .cards {
      grid-template-columns: minmax(0, 1fr);
    }
  }
  @media (max-width: 479px) {
    .block {
      padding: var(--s-4);
    }
  }
</style>
