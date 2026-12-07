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
    type ChipRow,
  } from '@/composables/useChartDefaults'
  import type { ForecastSeriesPoint } from '@/api/arima'
  import type { ForecastData } from '@/types/prediction'

  // History plus the month-end path (main, with its 90% band); the ARIMA path and band join when showArima is on.
  const props = withDefaults(
    defineProps<{ forecast: ForecastData; color: string; monthEnd?: ForecastSeriesPoint[]; showArima?: boolean }>(),
    { monthEnd: () => [], showArima: true }
  )

  const { baseOptions } = useChartDefaults()
  const ARIMA_COLOR = TOKENS.ink2

  const pts = computed(() => props.forecast.points.map(p => ({ ...p, t: toTime(p.label) })))
  const hist = computed(() =>
    pts.value.filter(p => !p.isForecast && p.value != null).map(p => ({ x: p.t, y: p.value as number }))
  )
  const lastHist = computed(() => hist.value[hist.value.length - 1])
  // The first point of each path is the last observed month, so the line leaves the history.
  const joined = <T extends { x: number; y: number }>(ahead: T[]) =>
    lastHist.value && ahead.length ? [lastHist.value, ...ahead] : ahead

  const hasMe = computed(() => props.monthEnd.length > 0)
  const arimaOn = computed(() => props.showArima || !hasMe.value)
  const fc = computed(() =>
    joined(pts.value.filter(p => p.isForecast && p.value != null).map(p => ({ x: p.t, y: p.value as number })))
  )
  const band = computed(() =>
    pts.value
      .filter(p => p.isForecast && p.lowerBand != null && p.upperBand != null)
      .map(p => ({ x: p.t, y: [p.lowerBand as number, p.upperBand as number] }))
  )
  const me = computed(() => joined(props.monthEnd.map(p => ({ x: toTime(p.date), y: p.point }))))
  const meBand = computed(() =>
    props.monthEnd
      .filter(p => p.ci_lower != null && p.ci_upper != null)
      .map(p => ({ x: toTime(p.date), y: [p.ci_lower as number, p.ci_upper as number] }))
  )

  // One list drives the series and every per-series style array, so they always line up.
  const specs = computed(() => {
    const s: { type: string; name: string; data: unknown[]; color: string; width: number; dash: number; opacity: number }[] = []
    if (arimaOn.value)
      s.push({ type: 'rangeArea', name: 'ARIMA 90% interval', data: band.value, color: ARIMA_COLOR, width: 0, dash: 0, opacity: 0.1 })
    if (hasMe.value)
      s.push({ type: 'rangeArea', name: 'Month-end 90% interval', data: meBand.value, color: props.color, width: 0, dash: 0, opacity: 0.16 })
    s.push({ type: 'line', name: 'Historical', data: hist.value, color: props.color, width: 2, dash: 0, opacity: 1 })
    if (hasMe.value)
      s.push({ type: 'line', name: 'Month-end forecast', data: me.value, color: props.color, width: 2, dash: 5, opacity: 1 })
    if (arimaOn.value)
      s.push({ type: 'line', name: 'ARIMA', data: fc.value, color: ARIMA_COLOR, width: 2, dash: 2, opacity: 1 })
    return s
  })
  const series = computed(() => specs.value.map(({ type, name, data }) => ({ type, name, data })))

  // Lookups for the tooltip, keyed by month
  const histAt = computed(() => new Map(hist.value.map(p => [p.x, p.y])))
  const fcAt = computed(() => new Map(fc.value.slice(1).map(p => [p.x, p.y])))
  const bandAt = computed(() => new Map(band.value.map(p => [p.x, p.y])))
  const meAt = computed(() => new Map(me.value.slice(1).map(p => [p.x, p.y])))
  const meBandAt = computed(() => new Map(meBand.value.map(p => [p.x, p.y])))

  const decimals = computed(() => {
    const ys = [...hist.value.map(p => p.y), ...meBand.value.flatMap(p => p.y), ...(arimaOn.value ? band.value.flatMap(p => p.y) : [])]
    return ys.length && Math.max(...ys) - Math.min(...ys) < 20 ? 1 : 0
  })
  const money = (v: number, d = 2) => `$${v.toFixed(d)}`

  // Direct end labels: the higher path is labelled above its end, the lower one below.
  const endLabels = computed(() => {
    const a = arimaOn.value ? fc.value[fc.value.length - 1] : undefined
    const m = hasMe.value ? me.value[me.value.length - 1] : undefined
    const label = (p: { x: number; y: number }, text: string, color: string, above: boolean) => ({
      x: p.x,
      y: p.y,
      marker: { size: 0 },
      label: {
        text,
        textAnchor: 'end',
        offsetX: -4,
        offsetY: above ? -2 : 30,
        borderColor: 'transparent',
        style: { background: 'rgba(255, 255, 255, 0.85)', color, fontSize: '11px', fontWeight: 700, fontFamily: CHART_FONT },
      },
    })
    if (a && m) return [label(m, 'Month-end', TOKENS.ink, m.y >= a.y), label(a, 'ARIMA', ARIMA_COLOR, a.y > m.y)]
    if (m) return [label(m, 'Month-end', TOKENS.ink, true)]
    return a ? [label(a, 'ARIMA', ARIMA_COLOR, true)] : []
  })

  const options = computed<ApexOptions>(() => {
    const lh = lastHist.value
    const lastFuture = Math.max(
      arimaOn.value ? (fc.value[fc.value.length - 1]?.x ?? 0) : 0,
      me.value[me.value.length - 1]?.x ?? 0
    )
    return {
      ...baseOptions,
      chart: {
        ...baseOptions.chart,
        type: 'rangeArea',
        accessibility: {
          enabled: true,
          description: 'Monthly price: twelve months of history, then the month-end forecast with its 90% interval, and the ARIMA path when shown.',
        },
      },
      colors: specs.value.map(s => s.color),
      stroke: {
        width: specs.value.map(s => s.width),
        curve: 'straight',
        dashArray: specs.value.map(s => s.dash),
        lineCap: 'round',
      },
      fill: { opacity: specs.value.map(s => s.opacity) },
      grid: { ...baseOptions.grid, padding: { top: 4, right: 12, bottom: 0, left: 4 } },
      xaxis: { ...baseOptions.xaxis, ...timeAxis },
      yaxis: {
        tickAmount: 4,
        forceNiceScale: true,
        labels: {
          ...baseOptions.yaxis.labels,
          minWidth: 40,
          formatter: (v: number) => money(v, decimals.value),
        },
      },
      annotations: {
        xaxis:
          lh && lastFuture > lh.x
            ? [{ x: lh.x, x2: lastFuture, fillColor: TOKENS.ink, opacity: 0.025, borderColor: 'transparent' }]
            : [],
        points: endLabels.value,
      },
      tooltip: {
        ...baseOptions.tooltip,
        shared: true,
        intersect: false,
        custom: ({ seriesIndex, dataPointIndex, w }: { seriesIndex: number; dataPointIndex: number; w: { globals: { seriesX: number[][] } } }) => {
          const t = w.globals.seriesX[seriesIndex]?.[dataPointIndex]
          if (t == null) return ''
          const rows: ChipRow[] = []
          const h = histAt.value.get(t)
          const f = fcAt.value.get(t)
          const b = bandAt.value.get(t)
          const m = meAt.value.get(t)
          const mb = meBandAt.value.get(t)
          if (h != null) rows.push({ value: money(h), name: 'Historical', color: props.color })
          if (m != null) rows.push({ value: money(m), name: 'Month-end forecast', color: props.color, dashed: true })
          if (mb) rows.push({ value: `${money(mb[0])} to ${money(mb[1])}`, name: 'Month-end 90%' })
          if (arimaOn.value && f != null) rows.push({ value: money(f), name: 'ARIMA', color: ARIMA_COLOR, dashed: true })
          if (arimaOn.value && b) rows.push({ value: `${money(b[0])} to ${money(b[1])}`, name: 'ARIMA 90%' })
          return rows.length ? chipTooltip(monthLabel(t), rows) : ''
        },
      },
    }
  })
</script>

<template>
  <VueApexCharts type="rangeArea" height="300" :options="options" :series="series" />
</template>
