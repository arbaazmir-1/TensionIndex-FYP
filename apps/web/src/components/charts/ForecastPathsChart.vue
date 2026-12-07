<script setup lang="ts">
  import { computed, ref, watch } from 'vue'
  import type { ApexOptions } from 'apexcharts'
  import VueApexCharts from '@/components/charts/ApexChart.vue'
  import SkeletonBlock from '@/components/shared/SkeletonBlock.vue'
  import { fetchForecastPaths, type ForecastPaths } from '@/api/arima'
  import { COMMODITIES, TOKENS } from '@/lib/constants'
  import {
    chipTooltip,
    monthLabel,
    timeAxis,
    toTime,
    useChartDefaults,
    type ChipRow,
  } from '@/composables/useChartDefaults'
  import type { CommodityKey } from '@/types/commodity'

  // Walk-forward one-step forecasts (month-end start, ARIMA benchmark, naive) against the realised price.
  const KEYS: CommodityKey[] = ['oil', 'wheat', 'gas']
  const BASELINES = ['drift', 'naive', 'random_walk', 'seasonal_naive', 'month_end']
  const MONTH_END = 'month_end'

  const { baseOptions } = useChartDefaults()
  const active = ref<CommodityKey>('oil')
  const cache = ref<Partial<Record<CommodityKey, ForecastPaths | null>>>({})
  const loading = ref(false)

  watch(
    active,
    async k => {
      if (k in cache.value) return
      loading.value = true
      try {
        cache.value = { ...cache.value, [k]: await fetchForecastPaths(k, 1) }
      } catch {
        cache.value = { ...cache.value, [k]: null }
      } finally {
        loading.value = false
      }
    },
    { immediate: true }
  )

  const paths = computed(() => cache.value[active.value] ?? null)
  const color = computed(() => COMMODITIES[active.value].color)
  const arimaName = computed(
    () => paths.value?.models.find(m => !BASELINES.includes(m) && !/^S?ARIMAX/i.test(m)) ?? null
  )
  const naiveName = computed(() =>
    paths.value?.models.includes('naive') ? 'naive' : paths.value?.models.includes('random_walk') ? 'random_walk' : null
  )

  const money = (v: number) => `$${v.toFixed(2)}`
  const axisMoney = (v: number) => `$${Math.round(v)}`

  const wf = computed(() => {
    const p = paths.value
    if (!p || !arimaName.value) return null
    const arima = p.walkforward.filter(r => r.model === arimaName.value).map(r => ({ ...r, t: toTime(r.month) }))
    const naive = naiveName.value ? p.walkforward.filter(r => r.model === naiveName.value) : []
    const monthEnd = p.walkforward.filter(r => r.model === MONTH_END)
    const series = [
      {
        type: 'rangeArea',
        name: '90% interval',
        data: arima.filter(r => r.lo != null && r.hi != null).map(r => ({ x: r.t, y: [r.lo as number, r.hi as number] })),
      },
      { type: 'line', name: 'Actual', data: arima.map(r => ({ x: r.t, y: r.actual })) },
      { type: 'line', name: `${arimaName.value} one-step`, data: arima.map(r => ({ x: r.t, y: r.point })) },
    ]
    if (monthEnd.length) series.push({ type: 'line', name: 'Month-end start', data: monthEnd.map(r => ({ x: toTime(r.month), y: r.point })) })
    series.push({ type: 'line', name: 'Naive (last price)', data: naive.map(r => ({ x: toTime(r.month), y: r.point })) })
    return {
      arima,
      hasMonthEnd: monthEnd.length > 0,
      naiveAt: new Map(naive.map(r => [toTime(r.month), r.point])),
      monthEndAt: new Map(monthEnd.map(r => [toTime(r.month), r])),
      series,
    }
  })

  function frame(description: string): ApexOptions {
    return {
      ...baseOptions,
      chart: {
        ...baseOptions.chart,
        type: 'rangeArea',
        accessibility: { enabled: true, description },
      },
      grid: { ...baseOptions.grid, padding: { top: 4, right: 12, bottom: 0, left: 4 } },
      xaxis: { ...baseOptions.xaxis, ...timeAxis },
      yaxis: {
        tickAmount: 4,
        forceNiceScale: true,
        labels: { ...baseOptions.yaxis.labels, minWidth: 40, formatter: axisMoney },
      },
    }
  }

  const wfOptions = computed<ApexOptions>(() => {
    const d = wf.value
    return {
      ...frame('Walk-forward one-step forecasts with 90% interval against the realised price and the naive forecast.'),
      // band, actual, ARIMA, [month-end], naive
      colors: [color.value, color.value, color.value, ...(d?.hasMonthEnd ? [TOKENS.ink2] : []), TOKENS.ink4],
      stroke: {
        width: [0, 2, 1.75, ...(d?.hasMonthEnd ? [2] : []), 1.25],
        curve: 'straight',
        dashArray: [0, 0, 4, ...(d?.hasMonthEnd ? [9] : []), 0],
        lineCap: 'round',
      },
      fill: { opacity: [0.14, 1, 1, ...(d?.hasMonthEnd ? [1] : []), 1] },
      tooltip: {
        ...baseOptions.tooltip,
        shared: true,
        intersect: false,
        custom: ({ seriesIndex, dataPointIndex, w }: { seriesIndex: number; dataPointIndex: number; w: { globals: { seriesX: number[][] } } }) => {
          const t = w.globals.seriesX[seriesIndex]?.[dataPointIndex]
          const r = d?.arima.find(a => a.t === t)
          if (!d || !r) return ''
          const rows: ChipRow[] = [
            { value: money(r.actual), name: 'actual', color: color.value },
            { value: money(r.point), name: arimaName.value ?? 'ARIMA', color: color.value, dashed: true },
          ]
          if (r.lo != null && r.hi != null) rows.push({ value: `${money(r.lo)} to ${money(r.hi)}`, name: 'ARIMA 90%' })
          const me = d.monthEndAt.get(r.t)
          if (me) {
            rows.push({ value: money(me.point), name: 'month-end start', color: TOKENS.ink2, dashed: true })
            if (me.lo != null && me.hi != null) rows.push({ value: `${money(me.lo)} to ${money(me.hi)}`, name: 'month-end 90%' })
          }
          const nv = d.naiveAt.get(r.t)
          if (nv != null) rows.push({ value: money(nv), name: 'naive', color: TOKENS.ink4 })
          return chipTooltip(monthLabel(r.t), rows)
        },
      },
    }
  })

</script>

<template>
  <div class="paths">
    <div class="paths-top">
      <div class="tabs" role="tablist" aria-label="Commodity">
        <button
          v-for="k in KEYS"
          :key="k"
          class="tab"
          role="tab"
          :aria-selected="active === k"
          @click="active = k"
        >
          {{ COMMODITIES[k].name }}
        </button>
      </div>
      <div class="legend" aria-hidden="true">
        <span class="lg"><i class="key" :style="{ background: color }" />Actual</span>
        <span v-if="wf?.hasMonthEnd" class="lg"><i class="key dash long" style="color: var(--ink-2)" />Month-end start</span>
        <span class="lg"><i class="key dash" :style="{ color }" />ARIMA benchmark</span>
        <span class="lg"><i class="key band" :style="{ background: color }" />ARIMA 90%</span>
        <span class="lg"><i class="key" :style="{ background: 'var(--ink-4)' }" />Naive (last price)</span>
      </div>
    </div>

    <SkeletonBlock v-if="loading && !(active in cache)" height="320px" />
    <div v-else-if="!paths" class="empty">Forecast paths are not available from the API yet.</div>
    <div v-else>
      <figure class="fig-chart">
        <figcaption>
          <span class="fig-title">Walk-forward, one step ahead</span>
          <span class="fig-sub"><template v-if="wf?.hasMonthEnd">The month-end start carries last month's closing price forward; </template>{{ arimaName ?? 'ARIMA' }} is the benchmark, refit each year on an expanding window</span>
        </figcaption>
        <VueApexCharts v-if="wf" type="rangeArea" height="320" :options="wfOptions" :series="wf.series" />
        <div v-else class="empty">No walk-forward rows for this commodity.</div>
      </figure>
    </div>
  </div>
</template>

<style scoped>
  .paths-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: var(--s-4);
    flex-wrap: wrap;
    margin-bottom: var(--s-4);
  }
  .legend {
    display: flex;
    flex-wrap: wrap;
    gap: var(--s-2) var(--s-5);
    font-size: var(--fs-xs);
    color: var(--ink-2);
  }
  .lg {
    display: inline-flex;
    align-items: center;
    gap: var(--s-2);
  }
  .key {
    width: 16px;
    height: 2px;
    border-radius: 1px;
  }
  .key.dash.long {
    width: 24px;
    background: repeating-linear-gradient(90deg, currentColor 0 9px, transparent 9px 13px) !important;
  }
  .key.dash {
    background: repeating-linear-gradient(90deg, currentColor 0 4px, transparent 4px 7px) !important;
  }
  .key.band {
    height: 10px;
    opacity: 0.22;
    border-radius: 2px;
  }
  .fig-chart {
    margin: 0;
    min-width: 0;
  }
  .fig-chart figcaption {
    display: flex;
    flex-direction: column;
    gap: 2px;
    padding-left: 48px;
    margin-bottom: var(--s-2);
  }
  .fig-title {
    font-family: var(--font-display);
    font-size: var(--fs-sm);
    font-weight: 700;
    color: var(--ink);
  }
  .fig-sub {
    font-size: var(--fs-xs);
    color: var(--ink-3);
  }
</style>
