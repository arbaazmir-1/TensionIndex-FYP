<script setup lang="ts">
  import { computed } from 'vue'
  import type { ApexOptions } from 'apexcharts'
  import VueApexCharts from '@/components/charts/ApexChart.vue'
  import { TOKENS } from '@/lib/constants'
  import { CHART_FONT, chipTooltip, useChartDefaults } from '@/composables/useChartDefaults'
  import type { GrangerResult } from '@/types/api'

  // Smallest BH-adjusted p across lags per commodity, channel and predictor, on a log axis.
  const props = defineProps<{ rows: GrangerResult[] }>()

  const { baseOptions } = useChartDefaults()
  const ALPHA = 0.1
  const GOOD = '#488B5C'
  const COMMODITY: Record<string, string> = { brent: 'Brent', wheat: 'Wheat', gas: 'NatGas' }
  const DIRS = [
    { id: 'x_to_y', name: 'Tension → prices' },
    { id: 'y_to_x', name: 'Prices → tension' },
  ] as const

  const channelOf = (r: GrangerResult) =>
    (r.channel ?? '').replace('Channel 1 (returns)', 'returns').replace('Channel 2 (volatility)', 'volatility')
  const keyOf = (r: GrangerResult) =>
    `${COMMODITY[r.commodity] ?? r.commodity} · ${channelOf(r)} · ${(r.label ?? r.exogVariable).replace(/ \(lag\d+\)$/, '')}`

  const GROUPS = [
    { spec: 'default', header: 'TENSION INDICES' },
    { spec: 'exposure', header: 'EXPOSURE-MATCHED COUNTRY RISK' },
  ]
  const specOf = (r: GrangerResult) => r.spec ?? 'default'
  const used = computed(() => props.rows.filter(r => GROUPS.some(g => g.spec === specOf(r))))
  const rowId = (r: GrangerResult) => `${specOf(r)}|${keyOf(r)}`

  // Best (smallest p_BH) test per row and direction
  const best = computed(() => {
    const m = new Map<string, GrangerResult>()
    for (const r of used.value) {
      const k = `${rowId(r)}|${r.direction ?? 'x_to_y'}`
      const cur = m.get(k)
      if (!cur || r.pValueFdr < cur.pValueFdr) m.set(k, r)
    }
    return m
  })

  // Row layout: groups in order, closest first inside each; a header row only when 2+ groups.
  const layout = computed(() => {
    const present = GROUPS.filter(g => used.value.some(r => specOf(r) === g.spec))
    const minP = (id: string) => Math.min(...DIRS.map(d => best.value.get(`${id}|${d.id}`)?.pValueFdr ?? 1))
    const rows: { y: number; id: string | null; label: string }[] = []
    for (const g of present) {
      if (present.length > 1) rows.push({ y: rows.length + 1, id: null, label: g.header })
      const ids = [...new Set(used.value.filter(r => specOf(r) === g.spec).map(rowId))]
      ids.sort((a, b) => minP(a) - minP(b) || a.localeCompare(b))
      for (const id of ids) rows.push({ y: rows.length + 1, id, label: id.split('|')[1] })
    }
    return rows
  })
  const rowKeys = computed(() => layout.value.filter(r => r.id))
  const labelAt = computed(() => new Map(layout.value.map(r => [r.y, r.label])))
  const dirs = computed(() => DIRS.filter(d => used.value.some(r => (r.direction ?? 'x_to_y') === d.id)))

  const lg = (p: number) => Math.log10(Math.max(p, 1e-4))
  const xMin = computed(() => {
    const ps = [...best.value.values()].map(r => r.pValueFdr)
    return Math.max(-4, Math.min(-1, Math.floor(lg(Math.min(1, ...ps)))))
  })

  const series = computed(() =>
    dirs.value.map(d => ({
      name: d.name,
      data: rowKeys.value
        .map(row => {
          const r = best.value.get(`${row.id}|${d.id}`)
          return r
            ? { x: lg(r.pValueFdr), y: row.y, ...(r.pValueFdr < ALPHA ? { fillColor: GOOD } : {}) }
            : null
        })
        .filter(Boolean),
    }))
  )

  const fmtP = (p: number) => (p >= 0.1 ? p.toFixed(2) : p >= 0.01 ? p.toFixed(3) : p.toPrecision(1))

  const height = computed(() => layout.value.length * 26 + 56)

  const options = computed<ApexOptions>(() => {
    const n = layout.value.length
    const isX = dirs.value.map(d => d.id === 'x_to_y')
    return {
      ...baseOptions,
      chart: {
        ...baseOptions.chart,
        type: 'scatter',
        accessibility: {
          enabled: true,
          description: 'Smallest Benjamini-Hochberg adjusted Granger p per test family, log scale, with the 0.10 threshold.',
        },
      },
      colors: isX.map(x => (x ? TOKENS.ink : TOKENS.surface)),
      markers: {
        size: 6,
        strokeColors: isX.map(x => (x ? TOKENS.surface : TOKENS.ink2)),
        strokeWidth: isX.map(x => (x ? 1.5 : 2)),
        fillOpacity: 1,
        hover: { sizeOffset: 2 },
      },
      dataLabels: {
        enabled: true,
        textAnchor: 'start',
        offsetX: 10,
        offsetY: 4,
        background: { enabled: false },
        style: { colors: [TOKENS.ink], fontFamily: CHART_FONT, fontSize: '11px', fontWeight: 700 },
        formatter: (_v: string | number | number[], o?: { seriesIndex: number; dataPointIndex: number; w: { config: ApexOptions } }) => {
          const pt = o ? ((o.w.config.series?.[o.seriesIndex] as { data: { x: number }[] })?.data[o.dataPointIndex]) : null
          const p = pt ? 10 ** pt.x : 1
          return p < ALPHA ? fmtP(p) : ''
        },
      },
      grid: {
        ...baseOptions.grid,
        xaxis: { lines: { show: true } },
        yaxis: { lines: { show: false } },
        padding: { top: 6, right: 16, bottom: 0, left: 8 },
      },
      xaxis: {
        ...baseOptions.xaxis,
        type: 'numeric',
        min: xMin.value,
        max: 0,
        tickAmount: -xMin.value,
        // Decade ticks: 0.001, 0.01, 0.1, 1
        labels: { ...baseOptions.xaxis.labels, formatter: (v: string) => String(Number((10 ** Number(v)).toPrecision(1))) },
        crosshairs: { show: false },
        title: { text: 'smallest BH-adjusted p across lags (log scale)', style: { color: TOKENS.ink3, fontFamily: CHART_FONT, fontSize: '12px', fontWeight: 400 } },
      },
      yaxis: {
        reversed: true,
        min: 0.5,
        max: n + 0.5,
        tickAmount: n * 2,
        labels: {
          ...baseOptions.yaxis.labels,
          minWidth: 244,
          maxWidth: 244,
          style: { ...baseOptions.yaxis.labels.style, colors: TOKENS.ink2 },
          formatter: (v: number) => (Math.abs(v - Math.round(v)) < 1e-6 ? (labelAt.value.get(Math.round(v)) ?? '') : ''),
        },
      },
      annotations: {
        xaxis: [
          {
            x: lg(ALPHA),
            borderColor: TOKENS.accent,
            strokeDashArray: 4,
            borderWidth: 1.5,
            label: {
              text: 'BH 0.10',
              position: 'top',
              orientation: 'horizontal',
              textAnchor: 'end',
              offsetX: -4,
              borderColor: 'transparent',
              style: { background: 'transparent', color: TOKENS.accentInk, fontSize: '11px', fontWeight: 700, fontFamily: CHART_FONT },
            },
          },
        ],
      },
      legend: { show: false },
      states: { hover: { filter: { type: 'none' } }, active: { filter: { type: 'none' } } },
      tooltip: {
        ...baseOptions.tooltip,
        shared: false,
        intersect: true,
        custom: ({ seriesIndex, dataPointIndex }: { seriesIndex: number; dataPointIndex: number }) => {
          const d = dirs.value[seriesIndex]
          const pt = (series.value[seriesIndex]?.data[dataPointIndex] ?? null) as { y: number } | null
          const row = pt ? rowKeys.value.find(x => x.y === pt.y) : null
          const k = row?.label ?? null
          const r = row ? best.value.get(`${row.id}|${d.id}`) : null
          if (!r || !k) return ''
          return chipTooltip(
            k,
            [
              { value: fmtP(r.pValueFdr), name: `p (BH), lag ${r.lag}` },
              { value: d.name, name: 'direction' },
            ],
            r.pValueFdr < ALPHA ? 'Survives BH at 0.10' : null
          )
        },
      },
    }
  })
</script>

<template>
  <div v-if="!rowKeys.length" class="empty">No Granger rows returned.</div>
  <div v-else class="closest">
    <div class="legend" aria-hidden="true">
      <span v-for="d in dirs" :key="d.id" class="lg">
        <i class="dot" :class="d.id === 'x_to_y' ? 'filled' : 'ring'" />{{ d.name }}
      </span>
      <span class="lg"><i class="dot good" />survives BH at 0.10 (labelled)</span>
    </div>
    <VueApexCharts type="scatter" :height="height" :options="options" :series="series" />
  </div>
</template>

<style scoped>
  .legend {
    display: flex;
    flex-wrap: wrap;
    gap: var(--s-2) var(--s-5);
    margin-bottom: var(--s-2);
    font-size: var(--fs-xs);
    color: var(--ink-2);
  }
  .lg {
    display: inline-flex;
    align-items: center;
    gap: var(--s-2);
  }
  .dot {
    width: 10px;
    height: 10px;
    border-radius: 50%;
  }
  .dot.filled {
    background: var(--ink);
  }
  .dot.ring {
    background: var(--surface);
    box-shadow: inset 0 0 0 2px var(--ink-2);
  }
  .dot.good {
    background: var(--good);
  }
</style>
