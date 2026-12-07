<script setup lang="ts">
  import { onMounted, computed, ref } from 'vue'
  import { useGtiStore } from '@/stores/gti'
  import { useEventsStore } from '@/stores/events'
  import { useGti } from '@/composables/useGti'
  import PageHeader from '@/components/layout/PageHeader.vue'
  import SectionHeader from '@/components/shared/SectionHeader.vue'
  import ShockBadge from '@/components/shared/ShockBadge.vue'
  import SkeletonBlock from '@/components/shared/SkeletonBlock.vue'
  import GtiGauge from '@/components/charts/GtiGauge.vue'
  import GtiTimeline from '@/components/charts/GtiTimeline.vue'
  import CodeBlock from '@/components/shared/CodeBlock.vue'
  import AblationDeltas from '@/components/gti/AblationDeltas.vue'
  import GrangerFindings from '@/components/gti/GrangerFindings.vue'
  import { useArimaStore } from '@/stores/arima'
  import { monthLabel, toTime } from '@/composables/useChartDefaults'

  const store = useGtiStore()
  const eventsStore = useEventsStore()
  const arimaStore = useArimaStore()
  const { compositeScore, conflictScore, climateScore, riskLevel, riskLabel, asOfDate, conflictAboveReference, historicalMax, gtiError, methodNote, coverageEnd, nCountries, nStableCountries, corrWithTime, estimated, estimate, referenceYears, nRegions, longRun } = useGti()
  const pageLoading = ref(true)
  const pageError = ref<string | null>(null)

  const conflictBars = computed(() => store.composite?.conflict.bars ?? [])
  const climateBars = computed(() => store.composite?.climate.bars ?? [])
  // 'May 2025' from the coverage end date served with the composite
  const timelineSpan = computed(() => {
    const t = store.timeline
    const first = store.longRun[0] ?? t[0]
    return t.length ? `${first.date.slice(0, 4)} to ${t[t.length - 1].date.slice(0, 4)}` : ''
  })
  const coverageMonth = computed(() => (coverageEnd.value ? monthLabel(toTime(coverageEnd.value.slice(0, 7))) : null))
  const backtest = computed(() => estimate.value?.backtest?.conflict_sub ?? null)
  const hasEstimate = computed(() => store.timeline.some(p => p.estimated))

  const longRunN = computed(() => longRun.value?.nCountries ?? 46)
  const GTI_FORMULA = computed(() => `# Conflict (ACLED, ${nStableCountries.value ?? 'global'} countries covered since 2018)
fpc          = monthly fatalities / countries with an event
conflict_raw = 0.6 * fpc + 0.4 * trailing 3-month mean(fpc)
conflict_sub = 100 * (raw - min_ref) / (max_ref - min_ref)
# conflict ref = ${referenceYears.value}

# Disaster (EM-DAT, global throughout)
disaster_raw = 0.5 * deaths + 0.5 * affected
climate_sub  = 100 * (raw - min_ref) / (max_ref - min_ref)
# disaster ref = 2003-2019

# GTI
gti = 0.6 * conflict_sub + 0.4 * climate_sub
# above 100 = above the reference range

# Africa long-run index: the same formula on the
# ${longRunN.value} countries covered since 2003, ref = 2003-2019.
# After the last complete ACLED month, ACLED's monthly
# aggregates are scaled per country (12-month ratio).`)

  onMounted(async () => {
    pageLoading.value = true
    pageError.value = null
    const results = await Promise.allSettled([
      store.fetchComposite(),
      store.fetchTimeline(),
      eventsStore.fetchAllEvents(),
      arimaStore.fetchAll(),
    ])
    if (results.some(result => result.status === 'rejected')) {
      pageError.value = 'Some GTI data could not be loaded from the APIs.'
    }
    pageLoading.value = false
  })
</script>

<template>
  <div class="animate-fade-up">
    <PageHeader eyebrow="What we measured and what it showed" title="Global Tension Index" />

    <!-- 1. What we measured -->
    <header class="part">
      <div class="label">1 · WHAT WE MEASURED</div>
      <h2 class="part-title">A monthly index of conflict deaths and disaster impact</h2>
      <p class="part-body">
        The Global Tension Index counts conflict fatalities per covered country across the
        {{ nStableCountries ?? 'global set of' }} countries<template v-if="nRegions"> in {{ nRegions }} regions</template>
        that ACLED has covered since 2018, scaled against a fixed {{ referenceYears }} reference, and adds an EM-DAT
        disaster sub-score. It is a descriptive summary of how much conflict and disaster the world saw each month.
      </p>
      <p class="part-body">
        ACLED's conflict data goes global in 2018, so the headline index starts there. The Africa long-run
        index covers the {{ longRunN }} countries with continuous data since 2003, all in Africa, and keeps the
        earlier history.
      </p>
    </header>

    <!-- 3-column score cards -->
    <div class="grid-3">
      <!-- Composite gauge -->
      <section class="card gti-card" v-reveal>
        <div class="label">COMPOSITE SCORE</div>
        <!-- Loading skeleton -->
        <template v-if="pageLoading">
          <SkeletonBlock width="100%" height="170px" style="margin-top: 20px; max-width: 340px; align-self: center" />
          <SkeletonBlock width="120px" height="14px" style="margin: 16px auto 0" />
        </template>
        <div v-else class="gauge-wrap">
          <!-- score=null renders the grayed offline arc -->
          <GtiGauge :score="compositeScore">
            <template v-if="compositeScore !== null">
              <span class="gauge-meta num">/ 100 &nbsp;·&nbsp; historical max {{ historicalMax }}</span>
              <span v-if="asOfDate" class="label">AS OF {{ asOfDate.toUpperCase() }}<template v-if="estimated">, ESTIMATED</template></span>
              <ShockBadge :variant="riskLevel" :label="riskLabel" style="margin-top: 4px" />
            </template>
            <span v-else-if="gtiError" class="pill">BACKEND OFFLINE</span>
          </GtiGauge>
        </div>
        <div class="read-box">
          <h3 class="read-title">How to read this</h3>
          <p v-if="conflictAboveReference">
            Conflict is above 100: the latest month saw more conflict deaths per covered country than
            any month of {{ referenceYears.replace('-', ' to ') }}.
          </p>
          <p v-else>
            The Tension Index summarises how much conflict and disaster the world saw each month.
            100 marks the heaviest conflict month of {{ referenceYears.replace('-', ' to ') }}.
          </p>
          <p>It describes conditions; it does not predict price shocks on its own.</p>
          <p v-if="coverageMonth && estimated">
            Event-level conflict data runs to {{ coverageMonth }}; later months are estimated from ACLED's
            monthly aggregates.
          </p>
          <p v-else-if="coverageMonth">Conflict data currently runs to {{ coverageMonth }}.</p>
        </div>
      </section>

      <!-- Conflict input context -->
      <section class="card sub-card" v-reveal>
        <div class="label sub-label"><span class="key conflict" />CONFLICT INTENSITY</div>
        <div class="score-num">{{ conflictScore !== null ? conflictScore : 'n/a' }}</div>
        <div class="context-label">
          <template v-if="conflictScore === null">
            <span class="muted">backend offline</span>
          </template>
          <template v-else-if="conflictScore >= 100">
            <span class="above">ABOVE THE {{ referenceYears }} RANGE</span>
          </template>
          <template v-else>
            {{ conflictScore }}% of the {{ referenceYears }} maximum
          </template>
        </div>
        <p class="input-note">
          Weight 0.6 in the GTI. Fatalities per covered country-month on the
          {{ nStableCountries ?? 'global set of' }} countries ACLED has covered since 2018
          (<template v-if="estimated">about {{ nCountries ?? '-' }} active, the 12-month average</template><template v-else>{{ nCountries ?? '-' }} active this month</template>), so growth in ACLED's country coverage cannot
          inflate it.
        </p>
        <div class="bars-section">
          <template v-for="bar in conflictBars" :key="bar.label">
            <div class="bar-label">{{ bar.label }}</div>
            <div class="meter conflict" role="meter" :aria-valuenow="bar.value" aria-valuemin="0" aria-valuemax="100" :aria-label="bar.label">
              <div class="meter-fill" :style="{ width: `${bar.value}%` }" />
            </div>
          </template>
        </div>
      </section>

      <!-- Climate input context -->
      <section class="card sub-card" v-reveal>
        <div class="label sub-label"><span class="key climate" />CLIMATE STRESS</div>
        <div class="score-num">{{ climateScore !== null ? climateScore : 'n/a' }}</div>
        <div class="context-label">
          <template v-if="climateScore !== null">{{ climateScore }}% of the 2003-2019 maximum</template>
          <template v-else><span class="muted">backend offline</span></template>
        </div>
        <p class="input-note">
          Weight 0.4 in the GTI. EM-DAT deaths and people affected per month against a fixed
          2003-2019 reference (EM-DAT is global throughout). The latest months fill in as EM-DAT adds records.
        </p>
        <div class="bars-section">
          <template v-for="bar in climateBars" :key="bar.label">
            <div class="bar-label">{{ bar.label }}</div>
            <div class="meter climate" role="meter" :aria-valuenow="bar.value" aria-valuemin="0" aria-valuemax="100" :aria-label="bar.label">
              <div class="meter-fill" :style="{ width: `${bar.value}%` }" />
            </div>
          </template>
        </div>
      </section>
    </div>

    <!-- GTI Timeline -->
    <section class="card block" v-reveal>
      <SectionHeader
        :title="`Tension timeline${timelineSpan ? ' ' + timelineSpan : ''}`"
        subtitle="global index from 2018, Africa long-run index from 2003 in grey, events from the Event Explorer"
      />
      <div class="chart-wrap">
        <SkeletonBlock v-if="pageLoading && !store.timeline.length" height="280px" />
        <div v-else-if="!store.timeline.length" class="empty">
          {{ pageError ?? store.errorTimeline ?? 'No GTI timeline data available.' }}
        </div>
        <GtiTimeline v-else :data="store.timeline" :long-run="store.longRun" :events="eventsStore.events" :show-labels="true" :height="300" />
      </div>
      <p v-if="hasEstimate && coverageMonth" class="estimate-note">
        Months after {{ coverageMonth }} are estimated from ACLED's public monthly aggregates, scaled per country
        to the event data<template v-if="backtest">; on a 12-month back-test the conflict sub-score estimate is off by
        {{ backtest.mae.toFixed(1) }} points on average (at most {{ backtest.max_abs_error.toFixed(1) }})</template>.
      </p>
    </section>

    <!-- GTI Construction -->
    <section class="card block" v-reveal>
      <SectionHeader
        title="GTI Construction"
        :subtitle="methodNote ?? 'fixed 0.6 / 0.4 weights on two sub-scores scaled against fixed reference windows'"
      />
      <div class="grid-2">
        <div>
          <div class="label">Formula</div>
          <CodeBlock :code="GTI_FORMULA" />
        </div>
        <div class="prose">
          <p>
            The weights (0.6 conflict, 0.4 disaster) are a design choice, not a fitted quantity.
            The reference window is fixed, so a new month never rescales history, and a reading above
            100 means more intense than any month in that window.
          </p>
          <p>
            Fatalities are the measure least affected by reporting depth, and counting per covered
            country on a fixed country set keeps growth in ACLED coverage from moving the index
            (correlation with time {{ corrWithTime != null ? corrWithTime.toFixed(2) : '-' }}).
          </p>
        </div>
      </div>
    </section>

    <!-- 2. What it showed -->
    <header class="part">
      <div class="label">2 · WHAT IT SHOWED</div>
      <h2 class="part-title">Markets move first: on top of prices the monthly index adds no forecasting skill, and the Granger links run from prices to risk</h2>
    </header>

    <section class="card block" v-reveal>
      <SectionHeader
        title="Adding the tension block to the classifiers"
        subtitle="Out-of-window scores with and without the tension features, change with its 95% interval"
      />
      <SkeletonBlock v-if="pageLoading" height="220px" style="margin-top: 16px" />
      <AblationDeltas v-else class="after-head" />
    </section>

    <section class="card block" v-reveal>
      <SectionHeader
        title="Granger causality"
        subtitle="Stationary inputs, both directions, Benjamini-Hochberg correction within each commodity, channel and direction (alpha 0.10)"
      />
      <GrangerFindings class="after-head" />
    </section>
  </div>
</template>

<style scoped>
  .animate-fade-up > * + * {
    margin-top: var(--s-5);
  }
  .grid-3 {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: var(--s-5);
  }
  .grid-2 {
    display: grid;
    grid-template-columns: minmax(0, 7fr) minmax(0, 5fr);
    gap: var(--s-7);
    margin-top: var(--s-5);
  }
  .block {
    padding: var(--s-6);
  }

  /* Composite gauge card */
  .gti-card {
    display: flex;
    flex-direction: column;
  }
  .gauge-wrap {
    margin-top: var(--s-4);
  }
  .gauge-meta {
    font-size: var(--fs-sm);
    color: var(--ink-2);
  }
  /* Plain-language reading guide: ink text at 15px, not grey on beige */
  .read-box {
    margin-top: var(--s-5);
    padding-top: var(--s-4);
    border-top: 1px solid var(--line-2);
    font-size: 15px;
    line-height: 1.6;
    color: var(--ink);
  }
  .read-title {
    margin-bottom: var(--s-2);
    font-size: var(--fs-md);
    font-weight: 700;
    letter-spacing: -0.01em;
  }
  .read-box p + p {
    margin-top: 6px;
  }

  /* Sub-score cards */
  .sub-card {
    display: flex;
    flex-direction: column;
  }
  .sub-label {
    display: inline-flex;
    align-items: center;
    gap: var(--s-2);
  }
  .key {
    width: 8px;
    height: 8px;
    border-radius: 50%;
  }
  .key.conflict {
    background: var(--accent);
  }
  .key.climate {
    background: var(--climate);
  }
  .score-num {
    margin-top: var(--s-5);
    font-family: var(--font-display);
    font-size: clamp(56px, 4.6vw, 80px);
    font-weight: 600;
    letter-spacing: -0.045em;
    line-height: 0.95;
    color: var(--ink);
    font-variant-numeric: tabular-nums lining-nums;
  }
  .context-label {
    margin-top: var(--s-3);
    font-size: var(--fs-sm);
    color: var(--ink-2);
  }
  .above {
    font-size: var(--fs-2xs);
    font-weight: 700;
    letter-spacing: var(--tracking-label);
    color: var(--accent-ink);
  }
  .input-note {
    margin-top: var(--s-4);
    font-size: var(--fs-sm);
    line-height: 1.6;
    color: var(--ink-3);
  }
  .bars-section {
    margin-top: auto;
    padding-top: var(--s-5);
  }
  .bar-label {
    font-size: var(--fs-xs);
    color: var(--ink-2);
    margin-bottom: var(--s-2);
  }
  /* Meter: the fill carries the value, the track is a light step of the same hue */
  .meter {
    height: 8px;
    border-radius: var(--r-pill);
    overflow: hidden;
  }
  .meter.conflict {
    background: var(--accent-tint);
  }
  .meter.climate {
    background: #e7eef5;
  }
  .meter-fill {
    height: 100%;
    border-radius: var(--r-pill);
    transition: width 0.8s cubic-bezier(0.2, 0.7, 0.2, 1);
  }
  .meter.conflict .meter-fill {
    background: var(--accent);
  }
  .meter.climate .meter-fill {
    background: var(--climate);
  }

  .part {
    padding-top: var(--s-4);
  }
  .part-title {
    margin-top: var(--s-2);
    font-family: var(--font-display);
    font-size: var(--fs-xl);
    font-weight: 700;
    letter-spacing: -0.025em;
    line-height: 1.2;
    color: var(--ink);
    max-width: 44ch;
  }
  .part-body {
    margin-top: var(--s-3);
    max-width: 78ch;
    font-size: var(--fs-md);
    line-height: 1.65;
    color: var(--ink-2);
  }
  .after-head {
    margin-top: var(--s-5);
  }
  .chart-wrap {
    margin-top: var(--s-4);
  }
  .estimate-note {
    margin-top: var(--s-3);
    max-width: 78ch;
    font-size: var(--fs-sm);
    line-height: 1.6;
    color: var(--ink-2);
  }
  .prose {
    font-size: var(--fs-base);
    line-height: 1.75;
    color: var(--ink-2);
    max-width: 68ch;
    padding-top: var(--s-5);
  }
  .prose p + p {
    margin-top: var(--s-3);
  }

  @media (max-width: 1279px) {
    .grid-3 {
      grid-template-columns: 1fr 1fr;
    }
    .gti-card {
      grid-column: 1 / -1;
    }
    .grid-2 {
      grid-template-columns: 1fr;
    }
  }
</style>
