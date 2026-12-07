<script setup lang="ts">
  import { computed } from 'vue'
  import type { ApexOptions } from 'apexcharts'
  import VueApexCharts from '@/components/charts/ApexChart.vue'
  import { TOKENS } from '@/lib/constants'
  import { CHART_FONT, chipTooltip, useChartDefaults } from '@/composables/useChartDefaults'
  import type { FeatureImportanceItem } from '@/types/prediction'

  // One series, one colour: bar length carries the ranking, each bar is labelled at its tip.
  const props = defineProps<{ items: FeatureImportanceItem[] }>()

  const { baseOptions } = useChartDefaults()

  // 36px per row + a little air; floor at 220 for short lists.
  const chartHeight = computed(() => Math.max(220, props.items.length * 36 + 24))
  const maxVal = computed(() => Math.max(0, ...props.items.map(f => f.importance)))

  const series = computed(() => [{ name: 'Importance', data: props.items.map(f => f.importance) }])

  const options = computed<ApexOptions>(() => ({
    ...baseOptions,
    chart: {
      ...baseOptions.chart,
      type: 'bar',
      height: chartHeight.value,
      accessibility: { enabled: true, description: 'Feature importance by predictor, largest first.' },
    },
    plotOptions: {
      bar: {
        horizontal: true,
        barHeight: '44%',
        borderRadius: 3,
        borderRadiusApplication: 'end',
        dataLabels: { position: 'top' },
      },
    },
    colors: [TOKENS.ink],
    dataLabels: {
      enabled: true,
      offsetX: 30,
      textAnchor: 'start',
      formatter: (v: number) => v.toFixed(3),
      style: { colors: [TOKENS.ink], fontFamily: CHART_FONT, fontSize: '12px', fontWeight: 600 },
    },
    grid: {
      ...baseOptions.grid,
      xaxis: { lines: { show: false } },
      yaxis: { lines: { show: false } },
      padding: { top: 0, right: 48, bottom: 0, left: 8 },
    },
    xaxis: {
      ...baseOptions.xaxis,
      categories: props.items.map(f => f.label),
      max: maxVal.value * 1.12,
      labels: { show: false },
      axisBorder: { show: false },
      crosshairs: { show: false },
    },
    yaxis: {
      labels: {
        maxWidth: 280,
        style: { colors: TOKENS.ink2, fontFamily: CHART_FONT, fontSize: '13px', fontWeight: 400 },
      },
    },
    states: { hover: { filter: { type: 'lighten' } }, active: { filter: { type: 'none' } } },
    tooltip: {
      ...baseOptions.tooltip,
      custom: ({ dataPointIndex }: { dataPointIndex: number }) => {
        const f = props.items[dataPointIndex]
        return f ? chipTooltip(f.label, [{ value: f.importance.toFixed(4), name: 'importance' }]) : ''
      },
    },
  }))
</script>

<template>
  <VueApexCharts type="bar" :height="chartHeight" :options="options" :series="series" />
</template>
