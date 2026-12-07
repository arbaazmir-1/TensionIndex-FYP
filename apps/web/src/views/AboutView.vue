<script setup lang="ts">
  import { onMounted, computed, ref } from 'vue'
  import { useArimaStore } from '@/stores/arima'
  import { useGti } from '@/composables/useGti'
  import { useGtiStore } from '@/stores/gti'
  import { fetchShockHistory, type ShockHistoryRow } from '@/api/arima'
  import { COMMODITIES } from '@/lib/constants'
  import type { CommodityKey } from '@/types/commodity'

  const arimaStore = useArimaStore()
  const { nStableCountries } = useGti()

  // Case study rows: the served shock history for the three months around the invasion
  const CASE_KEYS: CommodityKey[] = ['oil', 'wheat', 'gas']
  const CASE_MONTHS = ['2022-01', '2022-02', '2022-03']
  const caseRows = ref<Partial<Record<CommodityKey, ShockHistoryRow[]>>>({})
  const caseLoading = ref(true)

  onMounted(async () => {
    const [, , ...hist] = await Promise.allSettled([arimaStore.fetchAll(), useGtiStore().fetchComposite(), ...CASE_KEYS.map(k => fetchShockHistory(k))])
    const next: Partial<Record<CommodityKey, ShockHistoryRow[]>> = {}
    hist.forEach((r, i) => {
      if (r.status === 'fulfilled') next[CASE_KEYS[i]] = r.value.filter(x => CASE_MONTHS.includes(x.month.slice(0, 7)))
    })
    caseRows.value = next
    caseLoading.value = false
  })

  const phases = [
    { num: '01', name: 'Data Collection', desc: 'FRED, ACLED, EM-DAT, World Bank, GIE AGSI, Yahoo Finance futures' },
    { num: '02', name: 'ETL & Features', desc: 'Monthly resampling, feature engineering' },
    { num: '03', name: 'Granger Tests', desc: 'Stationary inputs, both directions, per-commodity BH' },
    { num: '04', name: 'Model Dev', desc: 'Month-end start vs naive and ARIMA benchmarks · expanding-window shock classification' },
    { num: '05', name: 'GTI Build', desc: 'Coverage-invariant composites: global from 2018, Africa long-run from 2003' },
    { num: '06', name: 'Dashboard', desc: 'Vue 3 + FastAPI snapshot dashboard' },
  ]

  // Stack card: unique deployed classifier names joined with separator
  const deployedClassifiers = computed(() => {
    const clf = arimaStore.classifierMetrics as Record<string, any>
    const names = (['oil', 'wheat', 'gas'] as const)
      .map(k => clf[k]?.model as string | undefined)
      .filter((v): v is string => !!v)
    return [...new Set(names)].join(' · ')
  })

  // AUC range for the limitations text (L4)
  const aucRange = computed(() => {
    const clf = arimaStore.classifierMetrics as Record<string, any>
    const aucs = (['oil', 'wheat', 'gas'] as const)
      .map(k => clf[k]?.testRoc as number | undefined)
      .filter((v): v is number => v !== undefined)
    if (!aucs.length) return '-'
    return `${Math.min(...aucs).toFixed(3)}–${Math.max(...aucs).toFixed(3)}`
  })

  const wheatRow = computed(() => arimaStore.classifierMetrics.wheat)
  const wheatRule = computed(() => wheatRow.value?.labelRule?.replace(/^target_\w+:\s*/, '') ?? '')
  const wheatBase = computed(() => (wheatRow.value?.baseRate != null ? `${Math.round(wheatRow.value.baseRate * 100)} percent` : ''))

  const MONTH_NAME: Record<string, string> = { '01': 'Jan', '02': 'Feb', '03': 'Mar' }
  const pct1 = (v: number) => `${(v * 100).toFixed(1)}%`
  const signedPct = (v: number | null) => (v == null ? '-' : `${v >= 0 ? '+' : ''}${(v * 100).toFixed(1)}%`)
  function outcomeOf(r: ShockHistoryRow): { label: string; tone: string } {
    if (r.actualShock && r.predictedShock) return { label: 'Caught', tone: 'pill--good' }
    if (r.actualShock) return { label: 'Missed', tone: 'pill--attention' }
    if (r.predictedShock) return { label: 'False alarm', tone: '' }
    return { label: 'No shock', tone: 'pill--plain' }
  }
  const caseTable = computed(() =>
    CASE_KEYS.flatMap(k =>
      (caseRows.value[k] ?? []).map((r, i) => ({
        k,
        first: i === 0,
        name: COMMODITIES[k].name,
        month: `${MONTH_NAME[r.month.slice(5, 7)] ?? r.month.slice(5, 7)} ${r.month.slice(0, 4)}`,
        r,
        outcome: outcomeOf(r),
      }))
    )
  )

  // One neutral sentence, derived from the rows: caught / raised / missed per commodity
  const caseSentence = computed(() => {
    const SHORT: Record<CommodityKey, string> = { oil: 'Brent', wheat: 'wheat', gas: 'gas' }
    const caught: string[] = []
    const raised: string[] = []
    const missed: string[] = []
    for (const k of CASE_KEYS) {
      const rows = caseRows.value[k] ?? []
      const shocks = rows.filter(r => r.actualShock)
      if (!shocks.length) continue
      const base = arimaStore.classifierMetrics[k]?.baseRate ?? null
      const maxP = Math.max(...rows.map(r => r.shockProb))
      if (shocks.some(r => r.predictedShock)) caught.push(`caught the ${SHORT[k]} spike`)
      else if (base != null && maxP >= 1.5 * base) raised.push(`raised ${SHORT[k]}'s probability without crossing its alert threshold`)
      else missed.push(`missed the ${SHORT[k]} spike`)
    }
    const parts = [...caught, ...raised, ...missed]
    if (!parts.length) return ''
    const list = parts.length === 1 ? parts[0] : `${parts.slice(0, -1).join(', ')}, and ${parts[parts.length - 1]}`
    return `The models ${list}.`
  })
</script>

<template>
  <div class="animate-fade-up">
    <!-- Hero -->
    <header class="about-hero">
      <h1>TensionIndex</h1>
      <p class="about-sub">
        A Predictive Analytics System for Commodity Price Shock Detection Using Conflict and Climate
        Indicators
      </p>
      <blockquote class="research-q">
        "To what extent do geopolitical conflict events and climate disruptions jointly predict
        price shocks in oil, wheat, and natural gas markets beyond traditional supply and demand
        factors, and does Granger causality support a directional predictive relationship between
        these external signals and commodity price movements?"
      </blockquote>
    </header>

    <!-- Info strip -->
    <section class="card info-strip" v-reveal>
      <div class="info-cell">
        <div class="label">STUDENT</div>
        <div class="person-name">Abdullah Ibn Shahin</div>
        <div class="info-line num">I25032746 · BCSI</div>
        <div class="info-line">INTI International University</div>
      </div>
      <div class="info-cell">
        <div class="label">SUPERVISOR</div>
        <div class="person-name">Dr. Shahneela</div>
        <div class="info-line">Faculty of Data Science & IT</div>
      </div>
      <div class="info-cell">
        <div class="label">STACK</div>
        <div class="stack">
          Vue 3 + FastAPI · Express.js<br />
          Month-end forecast · ARIMA benchmark<template v-if="deployedClassifiers"> · {{ deployedClassifiers }}</template><br />
          ACLED · EM-DAT · FRED · GIE AGSI · World Bank
        </div>
      </div>
    </section>

    <!-- Phase strip -->
    <section class="card phases-card" v-reveal>
      <h2 class="section-title">Project Phases</h2>
      <ol class="phase-strip">
        <li v-for="ph in phases" :key="ph.num" class="phase-item">
          <div class="phase-num">PHASE {{ ph.num }}</div>
          <div class="phase-name">{{ ph.name }}</div>
          <div class="phase-desc">{{ ph.desc }}</div>
        </li>
      </ol>
    </section>

    <div class="prose-grid">
      <!-- Why This Project -->
      <section class="card prose-card" v-reveal>
        <h2 class="section-title">Why This Project</h2>
        <p class="prose">
          Most operational commodity forecasts are anchored in supply and demand fundamentals. The
          Iraq War of 2003, the Arab Spring of 2010–12, COVID-19 in 2020, the Ukraine War of 2022
          and the Iran-Israel escalation of 2024 all coincided with documented price shocks.
          TensionIndex asks whether conflict, disaster and geopolitical-risk indicators add anything
          to price-based shock classifiers, and whether Granger causality runs from them to prices.
          Conflict and climate shocks move these markets, and prices register them first:
          month-end and own-price information predict next-month shocks, monthly tension indices add
          no further skill on top of prices, and where Granger causality appears it runs from
          commodity prices to the risk indices. The framework is built to take faster signals next,
          such as daily news, shipping chokepoints and satellite crop data. Every number on the dashboard is generated by
          one reproducible pipeline.
        </p>
      </section>

      <!-- Limitations -->
      <section class="card prose-card" v-reveal>
        <h2 class="section-title limitations-title">Scope and limits</h2>
        <p class="prose">
          <strong>L1 - Forecasts:</strong> the month-end start is the main forecast. In walk-forward
          evaluation the AIC-selected ARIMA models match, and do not beat, the naive "last price"
          forecast at every horizon (MASE near 1, Diebold-Mariano p above 0.10).
        </p>
        <p class="prose">
          <strong>L2 - Granger causality:</strong> once predictors and the volatility proxy are made
          stationary and both directions are tested, no tension index Granger-causes monthly returns
          or volatility for any commodity at a 10 percent false-discovery rate. The links that
          survive run from prices to the risk indices.
        </p>
        <p class="prose">
          <strong>L3 - GTI is descriptive:</strong> the index summarises conflict fatalities per
          covered country (on the {{ nStableCountries ?? 'global set of' }} countries ACLED has covered since 2018, against a fixed
          2018-2019 reference) and disaster impact. ACLED goes global only in 2018, so earlier history comes from
          an Africa long-run series on the 46 countries covered since 2003. It is not a shock predictor.
        </p>
        <p class="prose">
          <strong>L4 - Classifier sample:</strong> shock months are rare, so out-of-window
          ROC-AUC values of {{ aucRange }} come with wide block-bootstrap intervals<template v-if="wheatRule">; wheat's shock
          label ({{ wheatRule }}) fires in about {{ wheatBase }} of months</template>, and where an
          operating point is no better than always predicting a shock the dashboard says so.
          Conflict-derived features are complete only to the last full ACLED month; later
          probabilities use forward-filled conflict inputs and are flagged.
        </p>
      </section>
    </div>

    <!-- Case study, computed from the served shock history -->
    <section class="card case-card" v-reveal>
      <div class="label">CASE STUDY</div>
      <h2 class="case-title">The Ukraine invasion (Jan-Mar 2022)</h2>
      <p class="case-intro">
        Out-of-window shock probability for each month, against the alert threshold of the model
        that scored it, next to the realised monthly return.
      </p>
      <div v-if="caseLoading" class="empty">Loading the shock history...</div>
      <div v-else-if="!caseTable.length" class="empty">Shock history is not available from the API yet.</div>
      <template v-else>
        <div class="table-scroll">
          <table class="data-table case-table">
            <thead>
              <tr><th>Commodity</th><th>Month</th><th class="r">Shock probability</th><th class="r">Alert threshold</th><th class="r">Realised return</th><th>Outcome</th></tr>
            </thead>
            <tbody>
              <tr v-for="row in caseTable" :key="row.k + row.month" :class="{ 'group-start': row.first }">
                <td class="strong">{{ row.first ? row.name : '' }}</td>
                <td>
                  {{ row.month }}
                  <span v-if="row.r.probSource !== 'oow'" class="case-src">{{ row.r.probSource === 'in_sample' ? 'in-sample' : row.r.probSource }}</span>
                </td>
                <td class="r strong">{{ pct1(row.r.shockProb) }}</td>
                <td class="r">{{ pct1(row.r.threshold) }}</td>
                <td class="r">{{ signedPct(row.r.monthlyReturn) }}</td>
                <td><span class="pill" :class="row.outcome.tone">{{ row.outcome.label }}</span></td>
              </tr>
            </tbody>
          </table>
        </div>
        <p v-if="caseSentence" class="case-sentence">{{ caseSentence }}</p>
      </template>
    </section>
  </div>
</template>

<style scoped>
  .animate-fade-up > * + * {
    margin-top: var(--s-5);
  }

  /* Hero: flush left, one large title */
  .about-hero {
    padding: var(--s-6) 0 var(--s-5);
    border-bottom: 1px solid var(--line-2);
  }
  .about-hero h1 {
    font-size: clamp(56px, 6vw, 96px);
    font-weight: 700;
    letter-spacing: -0.045em;
    line-height: 0.95;
    color: var(--ink);
  }
  .about-hero h1::after {
    content: '';
    display: inline-block;
    width: 0.16em;
    height: 0.16em;
    margin-left: 0.06em;
    border-radius: 50%;
    background: var(--accent);
  }
  .about-sub {
    margin-top: var(--s-4);
    max-width: 60ch;
    font-size: var(--fs-md);
    line-height: 1.6;
    color: var(--ink-2);
  }
  .research-q {
    margin: var(--s-6) 0 0;
    padding-left: var(--s-5);
    border-left: 3px solid var(--accent);
    max-width: 68ch;
    font-family: var(--font-display);
    font-size: clamp(18px, 1.5vw, 22px);
    font-weight: 500;
    line-height: 1.55;
    letter-spacing: -0.01em;
    color: var(--ink);
  }

  /* Info strip */
  .info-strip {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    padding: 0;
  }
  .info-cell {
    padding: var(--s-5) var(--s-6);
    min-width: 0;
  }
  .info-cell + .info-cell {
    border-left: 1px solid var(--line);
  }
  .person-name {
    margin: var(--s-3) 0 4px;
    font-family: var(--font-display);
    font-size: var(--fs-lg);
    font-weight: 700;
    letter-spacing: -0.015em;
    color: var(--ink);
  }
  .info-line {
    font-size: var(--fs-sm);
    color: var(--ink-2);
  }
  .stack {
    margin-top: var(--s-3);
    font-size: var(--fs-sm);
    line-height: 1.8;
    color: var(--ink-2);
  }

  /* Phases: a real sequence, so numbered */
  .phases-card {
    padding: var(--s-5) 0 0;
    overflow: hidden;
  }
  .phases-card .section-title {
    padding: 0 var(--s-6) var(--s-4);
  }
  .phase-strip {
    display: grid;
    grid-template-columns: repeat(6, minmax(0, 1fr));
    margin: 0;
    padding: 0;
    list-style: none;
    border-top: 1px solid var(--line);
  }
  .phase-item {
    padding: var(--s-4) var(--s-5) var(--s-5);
    min-width: 0;
  }
  .phase-item + .phase-item {
    border-left: 1px solid var(--line);
  }
  .phase-num {
    font-size: var(--fs-2xs);
    font-weight: 700;
    letter-spacing: var(--tracking-label);
    color: var(--accent-ink);
    margin-bottom: var(--s-2);
  }
  .phase-name {
    font-family: var(--font-display);
    font-size: var(--fs-md);
    font-weight: 700;
    color: var(--ink);
    margin-bottom: 4px;
  }
  .phase-desc {
    font-size: var(--fs-sm);
    line-height: 1.5;
    color: var(--ink-2);
  }

  .section-title {
    font-size: 18px;
    font-weight: 700;
    letter-spacing: -0.015em;
    color: var(--ink);
  }
  .limitations-title {
    color: var(--accent-ink);
  }

  .prose-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: var(--s-5);
    align-items: start;
  }
  .prose-card {
    padding: var(--s-6);
  }
  .prose {
    margin-top: var(--s-3);
    max-width: 72ch;
    font-size: var(--fs-base);
    line-height: 1.75;
    color: var(--ink-2);
  }
  .prose strong {
    color: var(--ink);
  }

  /* Case study */
  .case-card {
    padding: var(--s-6);
  }
  .case-title {
    margin-top: var(--s-2);
    font-size: clamp(22px, 2vw, 30px);
    font-weight: 700;
    letter-spacing: -0.025em;
    color: var(--ink);
  }
  .case-intro {
    margin-top: var(--s-2);
    max-width: 80ch;
    font-size: var(--fs-base);
    line-height: 1.6;
    color: var(--ink-2);
  }
  .case-table {
    margin-top: var(--s-4);
  }
  .case-table td.r,
  .case-table th.r {
    text-align: right;
  }
  .case-table tr.group-start td {
    border-top: 1px solid var(--line-2);
  }
  .case-src {
    margin-left: 6px;
    font-size: var(--fs-xs);
    color: var(--ink-3);
  }
  .case-sentence {
    margin-top: var(--s-5);
    max-width: 80ch;
    font-family: var(--font-display);
    font-size: var(--fs-lg);
    font-weight: 600;
    line-height: 1.45;
    letter-spacing: -0.01em;
    color: var(--ink);
  }

  @media (max-width: 1279px) {
    .phase-strip {
      grid-template-columns: repeat(3, minmax(0, 1fr));
    }
    .phase-item:nth-child(4) {
      border-left: none;
    }
    .phase-item:nth-child(n + 4) {
      border-top: 1px solid var(--line);
    }
    .prose-grid {
      grid-template-columns: 1fr;
    }
  }
</style>
