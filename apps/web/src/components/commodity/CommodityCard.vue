<script setup lang="ts">
  import { computed } from 'vue'
  import CountUp from '@/components/shared/CountUp.vue'
  import SparklineChart from '@/components/charts/SparklineChart.vue'
  import ShockBadge from '@/components/shared/ShockBadge.vue'
  import { COMMODITIES } from '@/lib/constants'
  import { monthLabel, toTime } from '@/composables/useChartDefaults'
  import type { ShockHistoryRow, ForecastSeriesPoint } from '@/api/arima'
  import type { CommodityKey, CommoditySummary, CommodityTimeSeries } from '@/types/commodity'

  const SPARK_MONTHS = 24

  const props = defineProps<{
    commodity: CommodityKey
    summary?: CommoditySummary
    history?: CommodityTimeSeries
    rows?: ShockHistoryRow[]
    /** normal (base) shock rate, 0 to 1 */
    baseRate?: number | null
    /** next month-end forecast point with its 90% range */
    forecast?: ForecastSeriesPoint | null
    lastObs?: string | null
  }>()

  const cfg = computed(() => COMMODITIES[props.commodity])
  const latest = computed(() => props.rows?.at(-1))
  const multiple = computed(() =>
    latest.value && props.baseRate ? latest.value.shockProb / props.baseRate : null,
  )
  const multipleStr = computed(() => {
    const m = multiple.value
    if (m == null) return 'n/a'
    if (m < 0.1) return '<0.1'
    return m < 10 ? m.toFixed(1) : m.toFixed(0)
  })

  // Track record: out-of-window months only, each scored by a model that never saw it.
  const track = computed(() => {
    const oow = (props.rows ?? []).filter(r => r.probSource === 'oow')
    if (!oow.length) return null
    return {
      alerts: oow.filter(r => r.predictedShock === 1).length,
      hits: oow.filter(r => r.predictedShock === 1 && r.actualShock === 1).length,
      shocks: oow.filter(r => r.actualShock === 1).length,
      from: monthLabel(toTime(oow[0].month)),
      to: monthLabel(toTime(oow[oow.length - 1].month)),
    }
  })

  const spark = computed(() => {
    const h = props.history
    if (!h?.prices.length) return null
    return { data: h.prices.slice(-SPARK_MONTHS), labels: h.labels.slice(-SPARK_MONTHS) }
  })

  const usd = (v: number) => `$${v.toFixed(2)}`
  const pct = (v: number) => `${(v * 100).toFixed(v < 0.1 ? 1 : 0)}%`
  const fcMonth = computed(() => (props.forecast ? monthLabel(toTime(props.forecast.date)) : ''))
  const priceMonth = computed(() => (props.lastObs ? monthLabel(toTime(props.lastObs)) : ''))
</script>

<template>
  <RouterLink
    :to="`/drilldown/${commodity}`"
    class="comm-card lift" v-reveal
    :aria-label="`${cfg.name}: open the drill-down`"
  >
    <div class="card-top">
      <span class="comm-name label">
        <span class="comm-dot" :style="{ background: cfg.color }" />{{ cfg.name }}
      </span>
      <ShockBadge
        v-if="latest"
        :variant="latest.predictedShock ? 'high' : 'low'"
        :label="latest.predictedShock ? 'ALERT' : 'NO ALERT'"
      />
    </div>

    <div class="risk">
      <div class="risk-row">
        <span class="risk-num figure"><CountUp :text="multipleStr" /><span class="times">×</span></span>
        <span class="risk-cap label">shock risk vs normal</span>
      </div>
      <p v-if="latest" class="risk-sub num">
        {{ pct(latest.shockProb) }} probability vs {{ baseRate != null ? pct(baseRate) : 'n/a' }} normal rate;
        alert above {{ pct(latest.threshold) }}
        <span v-if="!latest.featuresComplete" class="prov">(provisional, inputs incomplete)</span>
      </p>
    </div>

    <dl class="rows">
      <div v-if="summary" class="row">
        <dt class="label">Price{{ priceMonth ? `, ${priceMonth} avg` : '' }}</dt>
        <dd class="num">
          <b>{{ usd(summary.price) }}</b><span class="unit">{{ cfg.unit }}</span>
          <span class="chg">{{ summary.change30d >= 0 ? '▲' : '▼' }} {{ Math.abs(summary.change30d).toFixed(1) }}%</span>
        </dd>
      </div>
      <div v-if="forecast" class="row">
        <dt class="label">Next month, {{ fcMonth }}</dt>
        <dd class="num">
          <b>{{ usd(forecast.point) }}</b><span class="unit">{{ cfg.unit }}</span>
          <span v-if="forecast.ci_lower != null && forecast.ci_upper != null" class="range">
            90% range {{ usd(forecast.ci_lower) }} to {{ usd(forecast.ci_upper) }}
          </span>
        </dd>
      </div>
      <div v-if="track" class="row">
        <dt class="label">Track record, {{ track.from }} to {{ track.to }}</dt>
        <dd class="num">
          <b>{{ track.hits }} of {{ track.alerts }}</b> alerts met a shock;
          <b>{{ track.hits }} of {{ track.shocks }}</b> shocks caught
        </dd>
      </div>
    </dl>

    <div class="spark-wrap">
      <div class="spark-dots" :style="{ color: cfg.color }" aria-hidden="true" />
      <SparklineChart
        v-if="spark"
        :data="spark.data"
        :labels="spark.labels"
        :color="cfg.color"
        :format="usd"
      />
    </div>

    <span class="open">Open {{ cfg.name }} <span aria-hidden="true">→</span></span>
  </RouterLink>
</template>

<style scoped>
  .comm-card {
    position: relative;
    overflow: hidden;
    display: flex;
    flex-direction: column;
    min-width: 0;
    padding: var(--s-5) var(--s-5) var(--s-4);
    background: var(--surface);
    border: 1px solid var(--line-2);
    border-radius: var(--r-lg);
    box-shadow: var(--shadow-1);
    color: var(--ink);
    text-decoration: none;
  }
  .comm-card:focus-visible {
    outline: 2px solid var(--ink);
    outline-offset: 2px;
  }

  .card-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: var(--s-2);
  }
  .comm-name {
    display: inline-flex;
    align-items: center;
    gap: var(--s-2);
    color: var(--ink);
  }
  .comm-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    flex-shrink: 0;
  }

  .risk {
    margin-top: var(--s-5);
  }
  .risk-row {
    display: flex;
    align-items: baseline;
    flex-wrap: wrap;
    gap: var(--s-1) var(--s-3);
  }
  .risk-num {
    font-size: clamp(44px, 4.2vw, 64px);
    font-weight: 600;
  }
  .times {
    margin-left: 2px;
    font-size: 0.6em;
    color: var(--ink-3);
  }
  .risk-sub {
    margin-top: var(--s-2);
    font-size: var(--fs-sm);
    line-height: 1.5;
    color: var(--ink-2);
  }
  .prov {
    color: var(--accent-ink);
  }

  .rows {
    margin: var(--s-4) 0 0;
  }
  .row {
    padding: var(--s-3) 0;
    border-top: 1px solid var(--line);
  }
  .row dd {
    margin: 4px 0 0;
    display: flex;
    flex-wrap: wrap;
    align-items: baseline;
    gap: 2px var(--s-2);
    font-size: var(--fs-sm);
    line-height: 1.5;
    color: var(--ink-2);
  }
  .row b {
    font-family: var(--font-display);
    font-size: var(--fs-md);
    font-weight: 600;
    color: var(--ink);
  }
  .unit {
    color: var(--ink-3);
    margin-left: -4px;
  }
  .chg {
    padding: 1px 6px;
    border-radius: var(--r-xs);
    background: var(--surface-2);
    font-size: var(--fs-xs);
    font-weight: 600;
  }
  .range {
    font-size: var(--fs-xs);
    color: var(--ink-3);
  }

  .spark-wrap {
    position: relative;
    height: 56px;
    margin: var(--s-2) calc(var(--s-5) * -1) 0;
  }
  .spark-dots {
    position: absolute;
    inset: -8px 0 0 30%;
    background-image: radial-gradient(circle, currentColor 0.9px, transparent 1.3px);
    background-size: 7px 7px;
    opacity: 0.32;
    -webkit-mask-image: linear-gradient(to top left, #000 0%, transparent 72%);
    mask-image: linear-gradient(to top left, #000 0%, transparent 72%);
    pointer-events: none;
  }

  .open {
    margin-top: var(--s-3);
    font-size: var(--fs-sm);
    font-weight: 600;
    color: var(--ink);
  }
</style>
