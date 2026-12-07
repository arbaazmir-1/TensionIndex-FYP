<script setup lang="ts">
  import { computed, ref } from 'vue'
  import type { ApexOptions } from 'apexcharts'
  import VueApexCharts from '@/components/charts/ApexChart.vue'
  import { TOKENS } from '@/lib/constants'
  import { CHART_FONT, chipTooltip, useChartDefaults } from '@/composables/useChartDefaults'
  import type { GrangerResult } from '@/types/api'

  // BH-adjusted p by lag: one panel per commodity, rows = channel x predictor.
  const props = defineProps<{ rows: GrangerResult[] }>()

  const { baseOptions } = useChartDefaults()
  const COMMODITY: Record<string, string> = { brent: 'Brent', wheat: 'Wheat', gas: 'NatGas' }
  const ALPHA = 0.1
  const MISSING = -1

  const hasDir = computed(() => props.rows.some(r => r.direction))
  const direction = ref('x_to_y')

  const filtered = computed(() =>
    props.rows.filter(r => !hasDir.value || (r.direction ?? 'x_to_y') === direction.value)
  )

  const channelOf = (r: GrangerResult) =>
    (r.channel ?? '')
      .replace('Channel 1 (returns)', 'Returns')
      .replace('Channel 2 (volatility)', 'Volatility')
  const rowKey = (r: GrangerResult) => `${channelOf(r)} · ${r.label ?? r.exogVariable}`

  const lags = computed(() => [...new Set(filtered.value.map(r => r.lag))].sort((a, b) => a - b))
  const commodities = computed(() =>
    Object.keys(COMMODITY).filter(c => filtered.value.some(r => r.commodity === c))
  )
  const rowKeys = computed(() => [...new Set(filtered.value.map(rowKey))].sort())
  const byCell = computed(
    () => new Map(filtered.value.map(r => [`${r.commodity}|${rowKey(r)}|${r.lag}`, r]))
  )

  // ApexCharts draws series[0] at the bottom, so reverse to read top-down.
  const seriesFor = (c: string) =>
    [...rowKeys.value].reverse().map(k => ({
      name: k,
      data: lags.value.map(l => ({
        x: String(l),
        y: byCell.value.get(`${c}|${k}|${l}`)?.pValueFdr ?? MISSING,
      })),
    }))

  const RANGES = [
    { from: -1.5, to: -0.5, color: TOKENS.surface2, foreColor: TOKENS.ink3, name: 'not tested' },
    { from: 0, to: 0.0099999, color: '#852F25', foreColor: '#FFFFFF', name: '< .01' },
    { from: 0.01, to: 0.0499999, color: '#B6463A', foreColor: '#FFFFFF', name: '.01-.05' },
    { from: 0.05, to: 0.0999999, color: '#E1897C', foreColor: TOKENS.ink, name: '.05-.10' },
    { from: 0.1, to: 0.2499999, color: '#A8A49C', foreColor: TOKENS.ink, name: '.10-.25' },
    { from: 0.25, to: 0.4999999, color: '#C9C6BF', foreColor: TOKENS.ink, name: '.25-.50' },
    { from: 0.5, to: 0.7499999, color: '#DFDDD8', foreColor: TOKENS.ink, name: '.50-.75' },
    { from: 0.75, to: 1.0001, color: '#EEEDEA', foreColor: TOKENS.ink2, name: '.75-1' },
  ]

  const fmtP = (p: number) => (p < 0.01 ? '<.01' : p.toFixed(2).replace(/^0/, ''))

  const optionsFor = (c: string, first: boolean): ApexOptions => ({
    ...baseOptions,
    chart: {
      ...baseOptions.chart,
      type: 'heatmap',
      accessibility: {
        enabled: true,
        description: `${COMMODITY[c]}: Benjamini-Hochberg adjusted Granger p-values by lag.`,
      },
    },
    plotOptions: {
      heatmap: {
        enableShades: false,
        radius: 3,
        useFillColorAsStroke: false,
        colorScale: { ranges: RANGES },
      },
    },
    stroke: { width: 2, colors: [TOKENS.surface] },
    dataLabels: {
      enabled: true,
      formatter: (v: string | number | number[]) => {
        const p = Number(v)
        return p < 0 ? '' : fmtP(p)
      },
      style: { fontFamily: CHART_FONT, fontSize: '13px', fontWeight: 600 },
    },
    grid: { ...baseOptions.grid, show: false, padding: { top: 0, right: 0, bottom: 0, left: 0 } },
    xaxis: {
      ...baseOptions.xaxis,
      type: 'category',
      axisBorder: { show: false },
      crosshairs: { show: false },
      labels: { ...baseOptions.xaxis.labels, formatter: (v: string) => `lag ${v}` },
    },
    yaxis: {
      labels: {
        show: first,
        ...baseOptions.yaxis.labels,
        minWidth: first ? 188 : 0,
        maxWidth: first ? 188 : 0,
        style: { ...baseOptions.yaxis.labels.style, colors: TOKENS.ink2 },
      },
    },
    states: { hover: { filter: { type: 'none' } }, active: { filter: { type: 'none' } } },
    // Panels stack below 1280px, so every panel needs its own row labels there.
    responsive: first
      ? []
      : [{ breakpoint: 1280, options: { yaxis: { labels: { show: true, minWidth: 188, maxWidth: 188 } } } }],
    tooltip: {
      ...baseOptions.tooltip,
      custom: ({ seriesIndex, dataPointIndex }: { seriesIndex: number; dataPointIndex: number }) => {
        const k = [...rowKeys.value].reverse()[seriesIndex]
        const lag = lags.value[dataPointIndex]
        const r = byCell.value.get(`${c}|${k}|${lag}`)
        if (!r) return chipTooltip(`${COMMODITY[c]} · ${k} · lag ${lag}`, [{ value: 'not tested' }])
        return chipTooltip(
          `${COMMODITY[c]} · ${k} · lag ${lag}`,
          [
            { value: r.pValueFdr.toFixed(4), name: 'p (BH)' },
            { value: r.pValue.toFixed(4), name: 'p' },
            ...(r.fStatistic != null ? [{ value: r.fStatistic.toFixed(2), name: 'F' }] : []),
          ],
          r.validatedFdr ? 'Survives BH at 0.10' : 'Not significant'
        )
      },
    },
  })

  const height = computed(() => rowKeys.value.length * 40 + 36)
</script>

<template>
  <div class="granger">
    <div v-if="hasDir" class="toggles">
      <div class="tabs" role="tablist" aria-label="Direction">
        <button class="tab" :class="{ active: direction === 'x_to_y' }" @click="direction = 'x_to_y'">Predictor to commodity</button>
        <button class="tab" :class="{ active: direction === 'y_to_x' }" @click="direction = 'y_to_x'">Commodity to predictor</button>
      </div>
    </div>

    <div class="scale" aria-hidden="true">
      <span class="scale-title">BH-adjusted p</span>
      <span v-for="r in RANGES.slice(1, 4)" :key="r.name" class="sw"><i :style="{ background: r.color }" />{{ r.name }}</span>
      <span class="thr" title="Cells left of this mark survive BH at 0.10">{{ ALPHA.toFixed(2) }}</span>
      <span v-for="r in RANGES.slice(4)" :key="r.name" class="sw"><i :style="{ background: r.color }" />{{ r.name }}</span>
      <span class="sw"><i :style="{ background: RANGES[0].color }" class="ring" />not tested</span>
    </div>

    <div v-if="!commodities.length" class="empty">No Granger rows returned.</div>
    <div v-else class="panels">
      <figure v-for="(c, i) in commodities" :key="c" class="panel" :class="{ first: i === 0 }">
        <figcaption class="panel-name">{{ COMMODITY[c] }}</figcaption>
        <VueApexCharts type="heatmap" :height="height" :options="optionsFor(c, i === 0)" :series="seriesFor(c)" />
      </figure>
    </div>
  </div>
</template>

<style scoped>
  .toggles {
    display: flex;
    flex-wrap: wrap;
    gap: var(--s-5);
    margin-bottom: var(--s-4);
  }
  .scale {
    display: flex;
    flex-wrap: nowrap;
    overflow-x: auto;
    white-space: nowrap;
    align-items: center;
    gap: var(--s-2) var(--s-4);
    margin-bottom: var(--s-4);
    font-size: var(--fs-xs);
    color: var(--ink-2);
  }
  .scale-title {
    font-weight: 700;
    color: var(--ink);
  }
  .sw {
    display: inline-flex;
    align-items: center;
    gap: 6px;
  }
  .sw i {
    width: 14px;
    height: 14px;
    border-radius: 3px;
  }
  .sw i.ring {
    box-shadow: inset 0 0 0 1px var(--line-2);
  }
  .thr {
    padding: 2px 8px;
    border-left: 2px solid var(--ink);
    border-right: 2px solid var(--ink);
    font-weight: 700;
    color: var(--ink);
  }
  .panels {
    display: grid;
    grid-template-columns: 1.6fr 1fr 1fr;
    gap: var(--s-4);
  }
  .panel {
    margin: 0;
    min-width: 0;
  }
  .panel-name {
    font-family: var(--font-display);
    font-size: var(--fs-sm);
    font-weight: 700;
    color: var(--ink);
    margin-bottom: var(--s-1);
    text-align: center;
  }
  .panel.first .panel-name {
    padding-left: 188px;
  }
  @media (max-width: 1280px) {
    .panels {
      grid-template-columns: 1fr;
    }
    .panel:not(.first) .panel-name {
      text-align: left;
    }
  }
</style>
