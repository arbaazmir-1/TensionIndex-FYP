<script setup lang="ts">
  import { computed } from 'vue'
  import type { ApexOptions } from 'apexcharts'
  import VueApexCharts from '@/components/charts/ApexChart.vue'
  import type { ClassifierMetricsRow } from '@/api/arima'
  import { COMMODITIES, TOKENS } from '@/lib/constants'
  import { CHART_FONT, chipTooltip, useChartDefaults, type ChipRow } from '@/composables/useChartDefaults'
  import type { CommodityKey } from '@/types/commodity'

  // Forest plot: out-of-window estimate with its 95% bootstrap interval and the chance level.
  const props = defineProps<{ metrics: Record<string, ClassifierMetricsRow> }>()

  const { baseOptions } = useChartDefaults()
  const KEYS: CommodityKey[] = ['oil', 'wheat', 'gas']

  const rows = computed(() => KEYS.filter(k => props.metrics[k]).map(k => ({ k, m: props.metrics[k]! })))

  const PANELS = [
    { id: 'roc', label: 'ROC-AUC', ci: 'roc_auc', value: (m: ClassifierMetricsRow) => m.testRoc },
    { id: 'pr', label: 'PR-AUC', ci: 'pr_auc', value: (m: ClassifierMetricsRow) => m.testPr },
  ] as const

  const f3 = (v: number) => v.toFixed(3)
  const f2 = (v: number) => v.toFixed(2)
  const isRow = (v: number) => Math.abs(v - Math.round(v)) < 1e-6

  type Pt = { x: number; y: number }
  interface Built {
    series: { name: string; data: Pt[] }[]
    kinds: ('ci' | 'est' | 'chance')[]
    keys: CommodityKey[]
  }

  const built = computed(() =>
    Object.fromEntries(
      PANELS.map(p => {
        const b: Built = { series: [], kinds: [], keys: [] }
        rows.value.forEach(({ k, m }, i) => {
          const y = i + 1
          const v = p.value(m)
          const ci = m.ci95?.[p.ci]
          if (ci) {
            b.series.push({ name: `${COMMODITIES[k].name} 95% CI`, data: [{ x: ci[0], y }, { x: ci[1], y }] })
            b.kinds.push('ci')
            b.keys.push(k)
          }
          b.series.push({ name: COMMODITIES[k].name, data: [{ x: v, y }] })
          b.kinds.push('est')
          b.keys.push(k)
          if (p.id === 'pr' && m.baseRate != null) {
            b.series.push({
              name: `${COMMODITIES[k].name} base rate`,
              data: [{ x: m.baseRate, y: y - 0.3 }, { x: m.baseRate, y: y + 0.3 }],
            })
            b.kinds.push('chance')
            b.keys.push(k)
          }
        })
        return [p.id, b]
      })
    ) as Record<'roc' | 'pr', Built>
  )

  const options = computed(() =>
    Object.fromEntries(
      PANELS.map(p => {
        const b = built.value[p.id]
        const n = rows.value.length
        const colorOf = (i: number) => (b.kinds[i] === 'chance' ? TOKENS.ink : COMMODITIES[b.keys[i]].color)
        const opts: ApexOptions = {
          ...baseOptions,
          chart: {
            ...baseOptions.chart,
            type: 'line',
            accessibility: {
              enabled: true,
              description: `${p.label} per commodity with 95% intervals and the chance level.`,
            },
          },
          colors: b.series.map((_, i) => colorOf(i)),
          stroke: {
            width: b.kinds.map(kd => (kd === 'ci' ? 3 : kd === 'chance' ? 2 : 0)),
            curve: 'straight',
            lineCap: 'round',
          },
          markers: {
            size: b.kinds.map(kd => (kd === 'est' ? 7 : 0)),
            strokeColors: TOKENS.surface,
            strokeWidth: 2,
            hover: { sizeOffset: 2 },
          },
          dataLabels: {
            enabled: true,
            enabledOnSeries: b.kinds.map((kd, i) => (kd === 'est' ? i : -1)).filter(i => i >= 0),
            formatter: (_v: string | number | number[], o?: { seriesIndex: number }) =>
              o ? f3(b.series[o.seriesIndex].data[0].x) : '',
            offsetY: -12,
            background: { enabled: false },
            style: { colors: [TOKENS.ink], fontFamily: CHART_FONT, fontSize: '12px', fontWeight: 700 },
          },
          grid: {
            ...baseOptions.grid,
            xaxis: { lines: { show: true } },
            yaxis: { lines: { show: false } },
            padding: { top: 8, right: 16, bottom: 0, left: 8 },
          },
          xaxis: {
            ...baseOptions.xaxis,
            type: 'numeric',
            min: 0,
            max: 1,
            tickAmount: 4,
            labels: { ...baseOptions.xaxis.labels, formatter: (v: string) => Number(v).toFixed(2) },
            crosshairs: { show: false },
          },
          yaxis: {
            reversed: true,
            min: 0.5,
            max: n + 0.5,
            tickAmount: n * 2,
            labels: {
              ...baseOptions.yaxis.labels,
              minWidth: 84,
              maxWidth: 84,
              style: { ...baseOptions.yaxis.labels.style, colors: TOKENS.ink, fontSize: '13px', fontWeight: 600 },
              formatter: (v: number) => (isRow(v) ? (COMMODITIES[rows.value[Math.round(v) - 1]?.k]?.name ?? '') : ''),
            },
          },
          annotations:
            p.id === 'roc'
              ? {
                  xaxis: [
                    {
                      x: 0.5,
                      borderColor: TOKENS.ink2,
                      strokeDashArray: 4,
                      borderWidth: 1,
                    },
                  ],
                }
              : {},
          legend: { show: false },
          tooltip: {
            ...baseOptions.tooltip,
            shared: false,
            intersect: true,
            custom: ({ seriesIndex }: { seriesIndex: number }) => {
              if (b.kinds[seriesIndex] !== 'est') return ''
              const k = b.keys[seriesIndex]
              const m = props.metrics[k]!
              const ci = m.ci95?.[p.ci]
              const out: ChipRow[] = [{ value: f3(p.value(m)), name: p.label, color: COMMODITIES[k].color }]
              if (ci) out.push({ value: `[${f2(ci[0])}, ${f2(ci[1])}]`, name: '95% CI' })
              const chance = p.id === 'roc' ? 'chance 0.50' : m.baseRate != null ? `base rate ${f2(m.baseRate)}` : null
              return chipTooltip(COMMODITIES[k].name, out, chance)
            },
          },
        }
        return [p.id, opts]
      })
    ) as Record<'roc' | 'pr', ApexOptions>
  )

  const height = computed(() => rows.value.length * 56 + 56)
</script>

<template>
  <div v-if="!rows.length" class="empty">Classifier metrics are not available.</div>
  <div v-else class="forest">
    <figure v-for="p in PANELS" :key="p.id" class="forest-panel">
      <figcaption class="forest-head">
        <span class="forest-title">{{ p.label }}</span>
        <span class="forest-note">
          <template v-if="p.id === 'roc'">dot = estimate, line = 95% CI, dashed = chance</template>
          <template v-else>dot = estimate, line = 95% CI, tick = base rate (chance)</template>
        </span>
      </figcaption>
      <VueApexCharts type="line" :height="height" :options="options[p.id]" :series="built[p.id].series" />
    </figure>
  </div>
</template>

<style scoped>
  .forest {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: var(--s-6);
  }
  .forest-panel {
    margin: 0;
    min-width: 0;
  }
  .forest-head {
    display: flex;
    align-items: baseline;
    gap: var(--s-3);
    flex-wrap: wrap;
    padding-left: 92px;
    margin-bottom: var(--s-1);
  }
  .forest-title {
    font-family: var(--font-display);
    font-size: var(--fs-sm);
    font-weight: 700;
    color: var(--ink);
  }
  .forest-note {
    font-size: var(--fs-xs);
    color: var(--ink-3);
  }
  @media (max-width: 1100px) {
    .forest {
      grid-template-columns: 1fr;
    }
  }
</style>
