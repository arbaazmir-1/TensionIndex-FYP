<script setup lang="ts">
  import { computed, onMounted, ref, watch } from 'vue'
  import type { ApexOptions } from 'apexcharts'
  import VueApexCharts from '@/components/charts/ApexChart.vue'
  import SkeletonBlock from '@/components/shared/SkeletonBlock.vue'
  import { fetchShockHistory, type ShockHistoryRow } from '@/api/arima'
  import { COMMODITIES, TOKENS } from '@/lib/constants'
  import {
    CHART_FONT,
    chipTooltip,
    monthLabel,
    niceScale,
    runsOf,
    timeAxis,
    toTime,
    useChartDefaults,
  } from '@/composables/useChartDefaults'
  import type { CommodityKey } from '@/types/commodity'

  // Monthly shock probability per commodity: out-of-window solid, in-sample grey, live dashed.
  const KEYS: CommodityKey[] = ['oil', 'wheat', 'gas']
  const SOURCE_LABEL: Record<string, string> = {
    in_sample: 'Fitted, not a forecast',
    oow: 'Out-of-window',
    live: 'Live, provisional',
  }

  // `since` (ISO month) trims the earliest fitted months; `commodity` shows only that commodity's panel.
  const props = defineProps<{ since?: string; commodity?: CommodityKey }>()

  const { baseOptions } = useChartDefaults()
  const data = ref<Partial<Record<CommodityKey, ShockHistoryRow[]>>>({})
  const loading = ref(true)
  const wanted = computed(() => (props.commodity ? [props.commodity] : KEYS))

  async function load() {
    const keys = wanted.value.filter(k => !data.value[k])
    if (!keys.length) return
    const res = await Promise.allSettled(keys.map(k => fetchShockHistory(k)))
    const next = { ...data.value }
    res.forEach((r, i) => {
      if (r.status !== 'fulfilled' || !Array.isArray(r.value)) return
      const rows = props.since ? r.value.filter(x => x.month >= props.since!) : r.value
      if (rows.length) next[keys[i]] = rows
    })
    data.value = next
    loading.value = false
  }
  onMounted(load)
  watch(wanted, load)

  const panels = computed(() => wanted.value.filter(k => data.value[k]?.length))
  const span = computed(() => {
    const ts = panels.value.flatMap(k => data.value[k]!.map(r => toTime(r.month)))
    return ts.length ? { min: Math.min(...ts), max: Math.max(...ts) } : { min: 0, max: 0 }
  })

  const pct = (v: number) => `${(v * 100).toFixed(1)}%`


  const chartSeries = computed(() =>
    Object.fromEntries(
      panels.value.map(k => {
        const rows = data.value[k]!
        const t = rows.map(r => toTime(r.month))
        // A point joins a segment when it, or the next month, has that source: segments touch.
        const pick = (src: string) =>
          rows.map((r, i) => ({
            x: t[i],
            y: r.probSource === src || rows[i + 1]?.probSource === src ? +(r.shockProb * 100).toFixed(2) : null,
          }))
        return [
          k,
          [
            { name: SOURCE_LABEL.in_sample, data: pick('in_sample') },
            { name: SOURCE_LABEL.oow, data: pick('oow') },
            { name: SOURCE_LABEL.live, data: pick('live') },
            {
              name: 'Decision threshold',
              data: rows.map((r, i) => ({ x: t[i], y: +(r.threshold * 100).toFixed(2) })),
            },
          ],
        ]
      })
    )
  )

  const bandLabelStyle = {
    background: 'rgba(255, 255, 255, 0.85)',
    color: TOKENS.ink2,
    fontSize: '11px',
    fontWeight: 600,
    fontFamily: CHART_FONT,
  }

  const chartOptions = computed(() =>
    Object.fromEntries(
      panels.value.map(k => {
        const rows = data.value[k]!
        const color = COMMODITIES[k].color
        const isLast = k === panels.value[panels.value.length - 1]
        const scale = niceScale(Math.max(...rows.map(r => Math.max(r.shockProb, r.threshold) * 100)), 4)

        // One faint band per contiguous run of fitted or live months (sources can interleave).
        const xaxisAnno: NonNullable<ApexOptions['annotations']>['xaxis'] = []
        const labelled = new Set<string>()
        for (const run of runsOf(rows, r => r.probSource)) {
          if (run.key !== 'in_sample' && run.key !== 'live') continue
          const start = toTime(run.from.month)
          const end = toTime(run.to.month)
          xaxisAnno.push({
            x: start,
            x2: end,
            fillColor: TOKENS.ink,
            opacity: run.key === 'live' ? 0.07 : 0.035,
            borderColor: 'transparent',
          })
          if (run.key === 'in_sample' && !labelled.has('in_sample')) {
            labelled.add('in_sample')
            xaxisAnno.push({
              x: start,
              borderColor: 'transparent',
              label: {
                text: SOURCE_LABEL.in_sample,
                position: 'top',
                orientation: 'horizontal',
                textAnchor: 'start',
                offsetX: 6,
                offsetY: 10,
                borderColor: 'transparent',
                style: bandLabelStyle,
              },
            })
          }
          if (run.key === 'live') {
            const runRows = rows.filter(r => r.probSource === 'live' && toTime(r.month) >= start && toTime(r.month) <= end)
            const incomplete = runRows.some(r => !r.featuresComplete)
            xaxisAnno.push({
              x: end,
              borderColor: 'transparent',
              label: {
                text: incomplete ? 'Live, inputs incomplete' : SOURCE_LABEL.live,
                position: 'top',
                orientation: 'horizontal',
                textAnchor: 'end',
                offsetX: -4,
                offsetY: 10,
                borderColor: 'transparent',
                style: { ...bandLabelStyle, color: TOKENS.accentInk },
              },
            })
          }
        }

        const opts: ApexOptions = {
          ...baseOptions,
          chart: {
            ...baseOptions.chart,
            // No chart.group: grouped charts would overwrite per-panel scales and colours.
            id: `shock-${k}`,
            type: 'line',
            accessibility: {
              enabled: true,
              description: `${COMMODITIES[k].name}: monthly shock probability with the decision threshold and actual shock months.`,
            },
          },
          colors: [TOKENS.ink4, color, color, TOKENS.ink2],
          stroke: {
            width: [1.5, 2, 2, 1],
            curve: ['straight', 'straight', 'straight', 'stepline'],
            dashArray: [0, 0, 4, 0],
            lineCap: 'round',
          },
          grid: { ...baseOptions.grid, padding: { top: 6, right: 12, bottom: 0, left: 4 } },
          xaxis: {
            ...baseOptions.xaxis,
            ...timeAxis,
            min: span.value.min,
            max: span.value.max,
            labels: { ...timeAxis.labels, show: isLast },
          },
          yaxis: {
            min: 0,
            max: scale.max,
            tickAmount: scale.ticks,
            labels: { ...baseOptions.yaxis.labels, minWidth: 44, maxWidth: 44, formatter: (v: number) => `${Math.round(v)}%` },
          },
          annotations: {
            xaxis: xaxisAnno,
            points: rows
              .filter(r => r.actualShock === 1)
              .map(r => ({
                x: toTime(r.month),
                y: scale.max,
                marker: { size: 3, fillColor: TOKENS.accent, strokeColor: TOKENS.surface, strokeWidth: 1, shape: 'circle' },
                label: { text: '' },
              })),
          },
          tooltip: {
            ...baseOptions.tooltip,
            shared: true,
            intersect: false,
            custom: ({ dataPointIndex }: { dataPointIndex: number }) => {
              const r = rows[dataPointIndex]
              if (!r) return ''
              const notes = [
                r.actualShock ? 'Actual shock month' : null,
                r.probSource === 'live' && !r.featuresComplete ? 'Conflict inputs incomplete' : null,
              ].filter(Boolean)
              return chipTooltip(
                monthLabel(toTime(r.month)),
                [
                  {
                    value: pct(r.shockProb),
                    name: SOURCE_LABEL[r.probSource] ?? r.probSource,
                    color: r.probSource === 'in_sample' ? TOKENS.ink4 : color,
                    dashed: r.probSource === 'live',
                  },
                  { value: pct(r.threshold), name: 'threshold', color: TOKENS.ink2 },
                ],
                notes.join(' · ') || null
              )
            },
          },
        }
        return [k, opts]
      })
    ) as Record<CommodityKey, ApexOptions>
  )

  const shockCount = (k: CommodityKey) => data.value[k]?.filter(r => r.actualShock === 1).length ?? 0
</script>

<template>
  <div class="shock-history">
    <div class="legend" aria-hidden="true">
      <span class="lg"><i class="key oow" :style="commodity ? { background: COMMODITIES[commodity].color } : undefined" />Out-of-window probability</span>
      <span class="lg"><i class="key fitted" />Fitted, not a forecast</span>
      <span class="lg"><i class="key live" />Live, provisional</span>
      <span class="lg"><i class="key thr" />Decision threshold</span>
      <span class="lg"><i class="dot" />Actual shock month</span>
    </div>

    <div v-if="loading" class="skel-stack">
      <SkeletonBlock v-for="i in 3" :key="i" height="150px" />
    </div>
    <div v-else-if="!panels.length" class="empty">
      Shock probability history is not available from the API yet.
    </div>
    <template v-else>
      <div v-for="k in panels" :key="k" class="panel">
        <div class="panel-head">
          <span class="panel-key" :style="{ background: COMMODITIES[k].color }" />
          <span class="panel-name">{{ COMMODITIES[k].name }}</span>
          <span class="panel-meta num">{{ shockCount(k) }} shock months</span>
        </div>
        <VueApexCharts
          type="line"
          :height="k === panels[panels.length - 1] ? 176 : 150"
          :options="chartOptions[k]"
          :series="chartSeries[k]"
        />
      </div>
    </template>
  </div>
</template>

<style scoped>
  .legend {
    display: flex;
    flex-wrap: wrap;
    gap: var(--s-2) var(--s-5);
    margin-bottom: var(--s-4);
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
    background: var(--ink-2);
  }
  .key.oow {
    background: linear-gradient(90deg, var(--oil) 33%, var(--wheat) 33% 66%, var(--gas) 66%);
  }
  .key.fitted {
    background: var(--ink-4);
  }
  .key.live {
    color: var(--ink-2);
    background: repeating-linear-gradient(90deg, currentColor 0 4px, transparent 4px 7px) !important;
  }
  .key.thr {
    height: 1px;
    background: var(--ink-2);
  }
  .dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: var(--accent);
  }
  .skel-stack {
    display: flex;
    flex-direction: column;
    gap: var(--s-3);
  }
  .panel + .panel {
    margin-top: var(--s-2);
    padding-top: var(--s-3);
    border-top: 1px solid var(--line);
  }
  .panel-head {
    display: flex;
    align-items: baseline;
    gap: var(--s-2);
    padding-left: 52px;
  }
  .panel-key {
    width: 14px;
    height: 2px;
    border-radius: 1px;
    align-self: center;
  }
  .panel-name {
    font-family: var(--font-display);
    font-size: var(--fs-sm);
    font-weight: 700;
    color: var(--ink);
  }
  .panel-meta {
    margin-left: auto;
    padding-right: 12px;
    font-size: var(--fs-xs);
    color: var(--ink-3);
  }
</style>
