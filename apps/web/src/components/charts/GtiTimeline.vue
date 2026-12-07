<script setup lang="ts">
  import { computed } from 'vue'
  import type { ApexOptions } from 'apexcharts'
  import VueApexCharts from '@/components/charts/ApexChart.vue'
  import { TOKENS } from '@/lib/constants'
  import {
    CHART_FONT,
    chipTooltip,
    monthLabel,
    timeAxis,
    toTime,
    useChartDefaults,
  } from '@/composables/useChartDefaults'
  import type { GtiTimePoint } from '@/types/gti'
  import type { TensionEvent } from '@/types/events'

  const props = defineProps<{
    data:        GtiTimePoint[]   // headline global index
    longRun?:    GtiTimePoint[]   // Africa long-run index, drawn muted behind it
    events:      TensionEvent[]
    showLabels?: boolean   // enable event name labels (off by default for /gti compact view)
    showMean?:   boolean   // add horizontal mean reference line
    height?:     number    // chart height in px (default 220)
  }>()

  const { baseOptions } = useChartDefaults()

  const chartHeight = computed(() => props.height ?? 220)
  const MONTH_MS = 31 * 864e5
  // Conservative plot width used only to keep event labels from colliding.
  const ASSUMED_PLOT_PX = 680

  type Pt = { x: number; y: number; est: boolean }
  const toPts = (d?: GtiTimePoint[]): Pt[] => (d ?? []).map(p => ({ x: toTime(p.date), y: p.score, est: !!p.estimated }))
  const points = computed(() => toPts(props.data))
  const longPts = computed(() => toPts(props.longRun))
  // Estimated months run as a dashed series joined at the last event-level month
  const split = (pts: Pt[]) => {
    const xy = pts.map(({ x, y }) => ({ x, y }))
    const i = pts.findIndex(p => p.est)
    return i > 0 ? [xy.slice(0, i), xy.slice(i - 1)] : [xy, []]
  }
  const hasEstimate = computed(() => points.value.some(p => p.est))
  const hasLongRun = computed(() => longPts.value.length > 0)
  // Order fixes the styles below: long-run (muted line), its estimate, global area, global estimate
  const series = computed(() => {
    const [g, gEst] = split(points.value)
    const [l, lEst] = split(longPts.value)
    return [
      { name: 'Africa long-run', type: 'line', data: l },
      { name: 'Africa long-run, estimated', type: 'line', data: lEst },
      { name: 'Global', type: 'area', data: g },
      { name: 'Global, estimated', type: 'area', data: gEst },
    ]
  })
  const allX = computed(() => [...longPts.value, ...points.value].map(p => p.x))
  const xMin = computed(() => (allX.value.length ? Math.min(...allX.value) : undefined))
  const xMax = computed(() => (allX.value.length ? Math.max(...allX.value) : undefined))
  // Values above 100 are real (above the reference range): extend the axis rather than clip
  const yMax = computed(() => {
    const top = Math.max(100, ...points.value.map(p => p.y), ...longPts.value.map(p => p.y))
    return Math.ceil(top / 20) * 20
  })

  // Mean score for the optional reference line
  const meanScore = computed(() => {
    if (!props.data.length) return 50
    const sum = props.data.reduce((acc, p) => acc + p.score, 0)
    return Math.round((sum / props.data.length) * 10) / 10
  })

  const spans = computed(() =>
    props.events.map(e => {
      const start = toTime(e.startDate ?? e.date)
      return { e, start, end: e.endDate ? toTime(e.endDate) : start + MONTH_MS }
    })
  )
  const eventAt = (t: number) => spans.value.find(s => t >= s.start && t <= s.end)?.e.name ?? null

  // Event labels flip left near the right edge and drop a row when they would overlap.
  const labelLayout = computed(() => {
    const lo = xMin.value
    const hi = xMax.value
    if (lo === undefined || hi === undefined || hi <= lo) return spans.value.map(() => ({ row: 0, flip: false }))
    const msPerPx = (hi - lo) / ASSUMED_PLOT_PX
    const items = spans.value.map((s, i) => {
      const w = (s.e.name.length * 6.4 + 14) * msPerPx
      const flip = s.start + w > hi
      return { i, from: flip ? s.start - w : s.start, to: flip ? s.start : s.start + w, flip }
    })
    const rowEnd: number[] = []
    const out: { row: number; flip: boolean }[] = []
    for (const it of [...items].sort((a, b) => a.from - b.from)) {
      let r = rowEnd.findIndex(end => it.from > end)
      if (r === -1) r = rowEnd.length
      rowEnd[r] = it.to
      out[it.i] = { row: r, flip: it.flip }
    }
    return out
  })

  const options = computed<ApexOptions>(() => ({
    ...baseOptions,
    chart: {
      ...baseOptions.chart,
      type: 'line',
      height: chartHeight.value,
      accessibility: {
        enabled: true,
        description: 'Global Tension Index by month from 2018 and the Africa long-run index from 2003, with shaded event windows.',
      },
    },
    colors: [TOKENS.ink4, TOKENS.ink4, TOKENS.accent, TOKENS.accent],
    stroke: { width: [1.25, 1.25, 2, 2], curve: 'straight', lineCap: 'round', dashArray: [0, 4, 0, 5] },
    fill: {
      type: ['solid', 'solid', 'gradient', 'gradient'],
      opacity: [1, 1, 1, 1],
      gradient: { type: 'vertical', shadeIntensity: 0, opacityFrom: 0.16, opacityTo: 0, stops: [0, 100] },
    },
    legend: { show: false },
    grid: { ...baseOptions.grid, padding: { top: 4, right: 12, bottom: 0, left: 4 } },
    xaxis: {
      ...baseOptions.xaxis,
      ...timeAxis,
      min: xMin.value,
      max: xMax.value,
    },
    yaxis: {
      min: 0,
      max: yMax.value,
      tickAmount: yMax.value / 20,
      labels: {
        ...baseOptions.yaxis.labels,
        minWidth: 28,
        formatter: (v: number) => String(Math.round(v)),
      },
    },
    annotations: {
      xaxis: spans.value.flatMap((s, i) => {
        const conflict = s.e.type === 'conflict'
        return [
          {
            x: s.start,
            x2: s.end,
            fillColor: conflict ? TOKENS.accent : TOKENS.climate,
            opacity: 0.08,
            borderColor: 'transparent',
          },
          {
            x: s.start,
            borderColor: conflict ? 'rgba(182, 70, 58, 0.55)' : 'rgba(41, 107, 159, 0.55)',
            borderWidth: 1,
            strokeDashArray: 0,
            label: props.showLabels
              ? {
                  text: s.e.name,
                  position: 'top',
                  orientation: 'horizontal',
                  textAnchor: labelLayout.value[i]?.flip ? 'end' : 'start',
                  offsetX: labelLayout.value[i]?.flip ? -3 : 3,
                  offsetY: 4 + (labelLayout.value[i]?.row ?? 0) * 18,
                  borderColor: 'transparent',
                  borderWidth: 0,
                  style: {
                    background: 'rgba(255, 255, 255, 0.92)',
                    color: TOKENS.ink2,
                    fontSize: '11px',
                    fontWeight: 600,
                    fontFamily: CHART_FONT,
                    padding: { left: 4, right: 4, top: 1, bottom: 2 },
                  },
                }
              : { text: '' },
          },
        ]
      }),
      // Optional mean reference line
      yaxis: props.showMean
        ? [
            {
              y: meanScore.value,
              borderColor: TOKENS.ink3,
              strokeDashArray: 4,
              borderWidth: 1,
              label: {
                text: `mean ${meanScore.value.toFixed(0)}`,
                position: 'right',
                textAnchor: 'end',
                borderColor: 'transparent',
                style: {
                  background: 'rgba(255, 255, 255, 0.92)',
                  color: TOKENS.ink2,
                  fontSize: '11px',
                  fontWeight: 600,
                  fontFamily: CHART_FONT,
                },
              },
            },
          ]
        : [],
    },
    tooltip: {
      ...baseOptions.tooltip,
      custom: ({ seriesIndex, dataPointIndex, w }: { seriesIndex: number; dataPointIndex: number; w: { globals: { seriesX: number[][] } } }) => {
        const t = w.globals.seriesX[seriesIndex]?.[dataPointIndex]
        const g = points.value.find(q => q.x === t)
        const l = longPts.value.find(q => q.x === t)
        if (t === undefined || (!g && !l)) return ''
        const rows = []
        if (g) rows.push({ value: g.y.toFixed(1), name: g.est ? 'Global, estimated' : 'Global', color: TOKENS.accent, dashed: g.est })
        if (l) rows.push({ value: l.y.toFixed(1), name: l.est ? 'Africa long-run, estimated' : 'Africa long-run', color: TOKENS.ink4, dashed: l.est })
        return chipTooltip(monthLabel(t), rows, eventAt(t))
      },
      shared: true,
    },
  }))
</script>

<template>
  <div class="gti-timeline">
    <VueApexCharts
      type="line"
      :height="chartHeight"
      :options="options"
      :series="series"
    />
    <div class="legend" aria-hidden="true">
      <span class="lg"><i class="key" />Global Tension Index, from 2018</span>
      <span v-if="hasLongRun" class="lg"><i class="key muted" />Africa long-run index, from 2003</span>
      <span v-if="hasEstimate" class="lg"><i class="key dash" />Estimated from ACLED monthly aggregates</span>
    </div>
  </div>
</template>

<style scoped>
  .gti-timeline {
    min-width: 0;
  }
  .legend {
    display: flex;
    flex-wrap: wrap;
    gap: var(--s-2) var(--s-5);
    margin-top: var(--s-2);
    padding-left: 36px;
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
    background: var(--accent);
  }
  .key.muted {
    height: 1.5px;
    background: var(--ink-4);
  }
  .key.dash {
    background: repeating-linear-gradient(90deg, var(--accent) 0 4px, transparent 4px 7px);
  }
</style>
