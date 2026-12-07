<script setup lang="ts">
  import { computed } from 'vue'
  import type { ShockHistoryRow } from '@/api/arima'
  import type { CommodityKey } from '@/types/commodity'
  import type { TensionEvent } from '@/types/events'

  // One card per event: did a shock happen in its window, and what the price did, from the served monthly rows.
  const props = defineProps<{ events: TensionEvent[]; rows: ShockHistoryRow[]; commodity: CommodityKey }>()

  const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
  const ym = (iso: string) => iso.slice(0, 7)
  const label = (iso: string) => `${MONTHS[Number(iso.slice(5, 7)) - 1]} ${iso.slice(0, 4)}`
  const signed = (v: number) => `${v >= 0 ? '+' : ''}${(v * 100).toFixed(0)}%`

  const PROB_KEY = { oil: 'brentProb', wheat: 'wheatProb', gas: 'gasProb' } as const
  const SRC_KEY = { oil: 'brent', wheat: 'wheat', gas: 'gas' } as const
  const SOURCE: Record<string, string> = { oow: 'out-of-window', in_sample: 'in-sample fit', live: 'live, provisional' }

  const cards = computed(() =>
    props.events.map(ev => {
      const from = ym(ev.startDate ?? ev.date)
      const to = ym(ev.endDate ?? ev.date)
      const win = props.rows.filter(r => ym(r.month) >= from && ym(r.month) <= to)
      const before = [...props.rows].reverse().find(r => ym(r.month) < from)
      const first = before ?? win[0]
      const last = win[win.length - 1]
      const move = first && last && first !== last ? last.price / first.price - 1 : null
      const shocks = win.filter(r => r.actualShock === 1)
      const peak = win.reduce<ShockHistoryRow | null>(
        (m, r) => (r.monthlyReturn != null && (!m || Math.abs(r.monthlyReturn) > Math.abs(m.monthlyReturn ?? 0)) ? r : m),
        null
      )
      const prob = ev[PROB_KEY[props.commodity]]
      const src = ev.probSource?.[SRC_KEY[props.commodity]]
      return {
        ev,
        window: from === to ? label(from + '-01') : `${label(from + '-01')} to ${label(to + '-01')}`,
        months: win.length,
        shocks: shocks.length,
        move,
        moveFrom: first ? label(first.month) : '',
        peak: peak && peak.monthlyReturn != null ? `${signed(peak.monthlyReturn)} in ${label(peak.month)}` : null,
        prob: prob != null ? `${prob}%` : null,
        source: src ? (SOURCE[src] ?? src) : null,
      }
    })
  )
</script>

<template>
  <div class="grid">
    <article v-for="c in cards" :key="c.ev.id" class="ev">
      <header class="ev-head">
        <h3 class="ev-name">{{ c.ev.name }}</h3>
        <p class="ev-sub">{{ c.ev.region }} · {{ c.window }}</p>
      </header>
      <dl class="rows">
        <div class="row">
          <dt class="label">Shock happened?</dt>
          <dd>
            <span class="pill" :class="c.shocks ? 'pill--attention' : 'pill--plain'">{{ c.shocks ? 'Yes' : 'No' }}</span>
            <span class="sub">{{ c.shocks }} of {{ c.months }} months</span>
          </dd>
        </div>
        <div class="row">
          <dt class="label">Price move</dt>
          <dd>
            <span class="big num">{{ c.move != null ? signed(c.move) : 'n/a' }}</span>
            <span v-if="c.move != null" class="sub">from {{ c.moveFrom }}</span>
          </dd>
        </div>
        <div v-if="c.peak" class="row">
          <dt class="label">Largest month</dt>
          <dd class="num">{{ c.peak }}</dd>
        </div>
        <div v-if="c.prob" class="row">
          <dt class="label">Mean model risk</dt>
          <dd>
            <span class="num">{{ c.prob }}</span>
            <span v-if="c.source" class="sub">{{ c.source }}</span>
          </dd>
        </div>
      </dl>
      <details v-if="c.ev.whyText" class="why">
        <summary>Reading</summary>
        <p>{{ c.ev.whyText }}</p>
      </details>
    </article>
  </div>
</template>

<style scoped>
  .grid {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(min(100%, 260px), 1fr));
    gap: var(--s-3);
  }
  .ev {
    min-width: 0;
    padding: var(--s-4);
    border: 1px solid var(--line);
    border-radius: var(--r-md);
    background: var(--surface-2);
  }
  .ev-name {
    font-family: var(--font-display);
    font-size: var(--fs-md);
    font-weight: 700;
    color: var(--ink);
  }
  .ev-sub {
    margin-top: 2px;
    font-size: var(--fs-xs);
    color: var(--ink-3);
  }
  .rows {
    margin-top: var(--s-3);
  }
  .row {
    display: flex;
    flex-wrap: wrap;
    align-items: baseline;
    justify-content: space-between;
    gap: 4px var(--s-3);
    padding: 8px 0;
    border-top: 1px solid var(--line);
    font-size: var(--fs-sm);
    color: var(--ink);
  }
  .row dd {
    display: flex;
    align-items: baseline;
    gap: var(--s-2);
  }
  .big {
    font-family: var(--font-display);
    font-size: var(--fs-lg);
    font-weight: 600;
    letter-spacing: -0.02em;
  }
  .sub {
    font-size: var(--fs-xs);
    color: var(--ink-3);
  }
  .why {
    margin-top: var(--s-2);
    font-size: var(--fs-xs);
    line-height: 1.55;
    color: var(--ink-2);
  }
  .why summary {
    cursor: pointer;
    font-weight: 600;
    color: var(--ink);
  }
  .why p {
    margin-top: 6px;
  }
</style>
