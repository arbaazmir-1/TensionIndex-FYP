<script setup lang="ts">
  import { computed, onMounted, ref } from 'vue'
  import { useGtiStore } from '@/stores/gti'
  import SkeletonBlock from '@/components/shared/SkeletonBlock.vue'
  import GrangerHeatmap from '@/components/charts/GrangerHeatmap.vue'
  import GrangerClosestChart from '@/components/charts/GrangerClosestChart.vue'
  import type { GrangerResult } from '@/types/api'

  const store = useGtiStore()
  const loading = ref(true)
  const error = ref<string | null>(null)
  const commodityLabel: Record<'brent' | 'wheat' | 'gas', string> = { brent: 'Brent', wheat: 'Wheat', gas: 'Gas' }

  onMounted(async () => {
    try {
      await store.fetchGranger()
    } catch (e) {
      error.value = e instanceof Error ? e.message : 'Failed to load Granger results.'
    } finally {
      loading.value = false
    }
  })

  // ── Granger: every verdict is computed from the served rows (spec x direction) ──────────
  const specOf = (r: GrangerResult) => r.spec ?? 'default'
  const dirOf = (r: GrangerResult) => r.direction ?? 'x_to_y'
  // Two BH-corrected families: tension indices (spec "default") and exposure-matched country risk (spec "exposure").
  const grangerRows = computed(() => store.grangerResults.filter(r => specOf(r) === 'default'))
  const exposureRows = computed(() => store.grangerResults.filter(r => specOf(r) === 'exposure'))
  const familyRows = computed(() => [...grangerRows.value, ...exposureRows.value])
  const grangerGroup = (dir: string) => grangerRows.value.filter(r => dirOf(r) === dir)
  const exposureGroup = (dir: string) => exposureRows.value.filter(r => dirOf(r) === dir)
  const regionOf = (r: GrangerResult) => predictorShort(r).replace(/^GPR\s+/, '')
  const channelShort = (r: GrangerResult) =>
    (r.channel ?? '').replace('Channel 1 (returns)', 'returns').replace('Channel 2 (volatility)', 'volatility')
  const predictorShort = (r: GrangerResult) => (r.label ?? r.exogVariable).replace(/ \(lag\d+\)$/, '')
  const marketOf = (r: GrangerResult) => `${commodityLabel[r.commodity] ?? r.commodity} ${channelShort(r)}`

  function lagText(lags: number[]): string {
    const l = [...new Set(lags)].sort((a, b) => a - b)
    if (l.length === 1) return `lag ${l[0]}`
    const run = l.every((v, i) => i === 0 || v === l[i - 1] + 1)
    return run ? `lags ${l[0]}-${l[l.length - 1]}` : `lags ${l.join(', ')}`
  }
  function familiesOf(rows: GrangerResult[]) {
    const g = new Map<string, { r: GrangerResult; lags: number[] }>()
    for (const r of rows) {
      const k = `${r.commodity}|${channelShort(r)}|${predictorShort(r)}`
      const e = g.get(k) ?? { r, lags: [] }
      e.lags.push(r.lag)
      g.set(k, e)
    }
    return [...g.values()]
  }
  const arrow = (r: GrangerResult) =>
    dirOf(r) === 'y_to_x' ? `${marketOf(r)} lead ${predictorShort(r)}` : `${predictorShort(r)} leads ${marketOf(r)}`

  // Exposure family: country risk -> prices is the claim; the reverse direction is the detail.
  const exposureTile = computed(() => {
    const fwd = exposureGroup('x_to_y')
    if (!fwd.length) return null
    const rev = exposureGroup('y_to_x')
    const revS = rev.filter(r => r.validatedFdr)
    const pairs = [...new Map(revS.map(r => [r.commodity, `${commodityLabel[r.commodity] ?? r.commodity} → ${regionOf(r)}`])).values()]
    const n = fwd.filter(r => r.validatedFdr).length
    return {
      dir: 'exposure',
      title: 'Exposure-matched country risk → prices',
      tone: n > 0 ? 'good' : 'plain',
      total: fwd.length,
      n,
      detail: rev.length ? `prices → country risk: ${revS.length} / ${rev.length}${pairs.length ? ` (${pairs.join(', ')})` : ''}` : '',
    }
  })

  const grangerTiles = computed(() =>
    [
      { dir: 'x_to_y', title: 'Tension → prices', tone: 'plain' },
      { dir: 'y_to_x', title: 'Prices → tension', tone: 'good' },
    ]
      .map(d => {
        const rows = grangerGroup(d.dir)
        const survivors = rows.filter(r => r.validatedFdr)
        let detail: string
        if (survivors.length) detail = familiesOf(survivors).map(f => `${arrow(f.r)} (${lagText(f.lags)})`).join('; ')
        else {
          const closest = familiesOf([...rows].sort((a, b) => a.pValueFdr - b.pValueFdr)).slice(0, 2)
          detail = closest.length ? `closest: ${closest.map(f => `${arrow(f.r)}, p (BH) ${f.r.pValueFdr.toFixed(2)}`).join('; ')}` : ''
        }
        const tone = d.tone === 'good' && !survivors.length ? 'plain' : d.tone
        return { ...d, tone, total: rows.length, n: survivors.length, detail }
      })
      .concat(exposureTile.value ? [exposureTile.value] : [])
      .filter(t => t.total > 0)
  )

  const grangerSentence = computed(() => {
    const fwd = grangerGroup('x_to_y')
    if (!fwd.length) return ''
    const hasExposure = exposureGroup('x_to_y').length > 0
    const fwdN = [...fwd, ...exposureGroup('x_to_y')].filter(r => r.validatedFdr).length
    const first = fwdN === 0
      ? `Tension indices do not lead next-month returns or volatility${hasExposure ? ', even the country risk each market is exposed to' : ''}`
      : `${fwdN} tension-to-price test(s) survive BH correction`
    const reverse = [...grangerGroup('y_to_x'), ...exposureGroup('y_to_x')].some(r => r.validatedFdr)
    return reverse
      ? `${first}; where causality appears it runs from commodity prices to the uncertainty and risk indices.`
      : `${first}.`
  })

  function verdictLabel(validated: boolean): string {
    return validated ? 'SURVIVES' : 'NOT SIGNIFICANT'
  }

  // Full table (behind a disclosure): filterable by family and direction, survivors first
  const hasDir = computed(() => familyRows.value.some(r => r.direction))
  const hasExposure = computed(() => exposureRows.value.length > 0)
  const tableDir = ref<'all' | 'x_to_y' | 'y_to_x'>('all')
  const tableFamily = ref<'all' | 'default' | 'exposure'>('all')
  const DIR_LABEL: Record<string, string> = { x_to_y: 'tension → price', y_to_x: 'price → tension' }
  const FAMILY_LABEL: Record<string, string> = { default: 'tension index', exposure: 'country exposure' }
  const sortedGrangerRows = computed(() =>
    familyRows.value
      .filter(r => (tableFamily.value === 'all' || specOf(r) === tableFamily.value) && (tableDir.value === 'all' || dirOf(r) === tableDir.value))
      .sort((a, b) =>
        Number(b.validatedFdr) - Number(a.validatedFdr) ||
        specOf(a).localeCompare(specOf(b)) ||
        dirOf(a).localeCompare(dirOf(b)) ||
        a.commodity.localeCompare(b.commodity) ||
        (a.channel ?? '').localeCompare(b.channel ?? '') ||
        a.exogVariable.localeCompare(b.exogVariable) ||
        a.lag - b.lag
      )
  )
</script>

<template>
  <div>
      <SkeletonBlock v-if="loading" height="180px" />
      <div v-else-if="error" class="empty">Failed to load Granger results: {{ error }}</div>
      <template v-else>
        <div class="verdicts">
          <div v-for="t in grangerTiles" :key="t.dir" class="verdict" :class="`verdict--${t.tone}`">
            <div class="verdict-num"><span>{{ t.n }}</span><span class="verdict-of">/ {{ t.total }}</span></div>
            <div class="verdict-title">{{ t.title }}</div>
            <div class="verdict-detail">{{ t.detail }}</div>
          </div>
        </div>
        <p v-if="grangerSentence" class="granger-sentence">{{ grangerSentence }}</p>

        <figure class="fig block-fig">
          <div class="fig-title">Closest to significance</div>
          <GrangerClosestChart :rows="familyRows" />
          <figcaption>Each row is one set of tests (commodity, channel, predictor); the dot sits at its smallest Benjamini-Hochberg adjusted p across lags, on a log scale. Dots left of the dashed 0.10 line survive and carry their p. The exposure-matched country-risk family is corrected separately.</figcaption>
        </figure>

        <figure class="fig block-fig">
          <GrangerHeatmap :rows="grangerRows" />
          <figcaption>Benjamini-Hochberg adjusted Granger p-values by lag, one panel per commodity. Accent cells survive per-commodity BH correction at 0.10; grey cells do not, darker grey being closer to the threshold.</figcaption>
        </figure>

        <details class="all-tests">
          <summary>Show all tests ({{ familyRows.length }})</summary>
          <div v-if="hasDir || hasExposure" class="table-filters">
            <div v-if="hasExposure" class="tabs" role="tablist" aria-label="Family">
              <button class="tab" :class="{ active: tableFamily === 'all' }" @click="tableFamily = 'all'">All families</button>
              <button class="tab" :class="{ active: tableFamily === 'default' }" @click="tableFamily = 'default'">Tension indices</button>
              <button class="tab" :class="{ active: tableFamily === 'exposure' }" @click="tableFamily = 'exposure'">Country exposure</button>
            </div>
            <div v-if="hasDir" class="tabs" role="tablist" aria-label="Direction">
              <button class="tab" :class="{ active: tableDir === 'all' }" @click="tableDir = 'all'">Both directions</button>
              <button class="tab" :class="{ active: tableDir === 'x_to_y' }" @click="tableDir = 'x_to_y'">Tension → price</button>
              <button class="tab" :class="{ active: tableDir === 'y_to_x' }" @click="tableDir = 'y_to_x'">Price → tension</button>
            </div>
          </div>
          <div class="table-scroll">
            <table class="data-table">
              <thead>
                <tr><th v-if="hasExposure">Family</th><th v-if="hasDir">Direction</th><th>Commodity</th><th>Channel</th><th>Predictor</th><th>Transform</th><th class="r">Lag</th><th class="r">F</th><th class="r">p</th><th class="r">p (BH)</th><th class="r">n</th><th>Verdict</th></tr>
              </thead>
              <tbody>
                <tr v-if="!sortedGrangerRows.length"><td colspan="12" class="empty">No Granger rows returned.</td></tr>
                <tr v-for="r in sortedGrangerRows" :key="`${specOf(r)}-${r.direction}-${r.commodity}-${r.channel}-${r.exogVariable}-${r.lag}`">
                  <td v-if="hasExposure">{{ FAMILY_LABEL[specOf(r)] ?? specOf(r) }}</td>
                  <td v-if="hasDir">{{ DIR_LABEL[dirOf(r)] ?? dirOf(r) }}</td>
                  <td class="strong">{{ commodityLabel[r.commodity] }}</td>
                  <td>{{ channelShort(r) }}</td>
                  <td>{{ r.label ?? r.exogVariable }}</td>
                  <td>{{ r.xTransform }} / {{ r.yTransform }}</td>
                  <td class="r">{{ r.lag }}</td>
                  <td class="r">{{ r.fStatistic != null ? r.fStatistic.toFixed(2) : '-' }}</td>
                  <td class="r">{{ r.pValue.toFixed(4) }}</td>
                  <td class="r">{{ r.pValueFdr.toFixed(4) }}</td>
                  <td class="r">{{ r.nObs ?? '-' }}</td>
                  <td><span :class="['pill', r.validatedFdr ? 'pill--good' : '']">{{ verdictLabel(r.validatedFdr) }}</span></td>
                </tr>
              </tbody>
            </table>
          </div>
        </details>
      </template>
  </div>
</template>

<style scoped>

  .block-fig {
    margin-bottom: var(--s-6);
  }
  .verdicts {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(min(100%, 260px), 1fr));
    gap: var(--s-3);
    margin-top: var(--s-5);
  }
  .verdict {
    padding: var(--s-4) var(--s-5) var(--s-5);
    border: 1px solid var(--line-2);
    border-radius: var(--r-md);
    background: var(--surface);
  }
  .verdict-num {
    display: flex;
    align-items: baseline;
    gap: 6px;
    font-family: var(--font-display);
    font-size: clamp(44px, 3.6vw, 60px);
    font-weight: 600;
    letter-spacing: -0.04em;
    line-height: 1;
    color: var(--ink);
    font-variant-numeric: tabular-nums lining-nums;
  }
  .verdict-of {
    font-size: 0.42em;
    font-weight: 500;
    letter-spacing: -0.01em;
    color: var(--ink-3);
  }
  .verdict-title {
    margin-top: var(--s-3);
    font-family: var(--font-display);
    font-size: var(--fs-md);
    font-weight: 700;
    color: var(--ink);
  }
  .verdict-detail {
    margin-top: 4px;
    font-size: var(--fs-sm);
    line-height: 1.5;
    color: var(--ink-2);
  }
  .verdict--good {
    background: var(--good-tint);
    border-color: var(--good-line);
  }
  .verdict--good .verdict-num,
  .verdict--good .verdict-title {
    color: var(--good-ink);
  }
  .verdict--muted {
    background: var(--surface-2);
    border-color: var(--line);
  }
  .verdict--muted .verdict-num {
    color: var(--ink-3);
  }
  .verdict--muted .verdict-title {
    color: var(--ink-2);
  }
  .granger-sentence {
    margin-top: var(--s-4);
    margin-bottom: var(--s-6);
    max-width: 90ch;
    font-family: var(--font-display);
    font-size: var(--fs-md);
    font-weight: 600;
    line-height: 1.5;
    color: var(--ink);
  }
  .fig-title {
    font-family: var(--font-display);
    font-size: var(--fs-sm);
    font-weight: 700;
    color: var(--ink);
    margin-bottom: var(--s-2);
  }
  /* All tests: closed by default */
  .all-tests {
    border-top: 1px solid var(--line-2);
    padding-top: var(--s-3);
  }
  .all-tests summary {
    display: inline-flex;
    align-items: center;
    gap: var(--s-2);
    padding: 6px 12px;
    border: 1px solid var(--line-2);
    border-radius: var(--r-sm);
    font-size: var(--fs-sm);
    font-weight: 600;
    color: var(--ink);
    cursor: pointer;
    list-style: none;
  }
  .all-tests summary::-webkit-details-marker {
    display: none;
  }
  .all-tests summary::before {
    content: '+';
    font-weight: 700;
    color: var(--ink-3);
  }
  .all-tests[open] summary::before {
    content: '−';
  }
  .all-tests summary:hover {
    border-color: var(--ink);
  }
  .table-filters {
    display: flex;
    flex-wrap: wrap;
    gap: var(--s-2) var(--s-6);
    margin: var(--s-4) 0 var(--s-2);
  }

  .data-table td.r,
  .data-table th.r {
    text-align: right;
  }

</style>
