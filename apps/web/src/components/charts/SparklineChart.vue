<script setup lang="ts">
  import { computed } from 'vue'
  import type { ApexOptions } from 'apexcharts'
  import VueApexCharts from '@/components/charts/ApexChart.vue'
  import { chipTooltip, monthLabel, toTime, useChartDefaults } from '@/composables/useChartDefaults'

  // Mini trend: faint line, soft fill, dashed guide and a value + date chip.
  const props = withDefaults(
    defineProps<{
      data: number[]
      /** ISO dates aligned with data; when given, the chip shows the month. */
      labels?: string[]
      color: string
      height?: number
      format?: (v: number) => string
    }>(),
    { labels: undefined, height: 64, format: (v: number) => v.toFixed(2) }
  )

  const { baseOptions } = useChartDefaults()

  const series = computed(() => [
    {
      name: 'Value',
      data: props.data.map((y, i) => ({ x: props.labels?.[i] ? toTime(props.labels[i]) : i, y })),
    },
  ])

  const options = computed<ApexOptions>(() => ({
    chart: {
      ...baseOptions.chart,
      type: 'area',
      sparkline: { enabled: true },
    },
    colors: [props.color],
    stroke: { width: 1.5, curve: 'smooth', lineCap: 'round' },
    fill: {
      type: 'gradient',
      gradient: { type: 'vertical', shadeIntensity: 0, opacityFrom: 0.2, opacityTo: 0, stops: [0, 95] },
    },
    xaxis: {
      type: props.labels ? 'datetime' : 'numeric',
      crosshairs: baseOptions.xaxis.crosshairs,
      tooltip: { enabled: false },
    },
    markers: { ...baseOptions.markers, hover: { size: 4 } },
    states: baseOptions.states,
    tooltip: {
      enabled: true,
      followCursor: false,
      custom: ({ dataPointIndex }: { dataPointIndex: number }) => {
        const iso = props.labels?.[dataPointIndex]
        return chipTooltip(iso ? monthLabel(toTime(iso)) : '', [
          { value: props.format(props.data[dataPointIndex]) },
        ])
      },
    },
  }))
</script>

<template>
  <VueApexCharts type="area" :height="height" :options="options" :series="series" />
</template>
