<script setup lang="ts">
  import { computed, onMounted, ref, watch } from 'vue'
  import { useDebounceFn } from '@vueuse/core'
  import ShockBadge from '@/components/shared/ShockBadge.vue'
  import { COMMODITIES } from '@/lib/constants'
  import { monthLabel, toTime } from '@/composables/useChartDefaults'
  import { fetchPresets, fetchPriceScenario } from '@/api/scenarios'
  import type { CommodityKey } from '@/types/commodity'
  import type { PriceInputs, PricePreset, PriceScenarioConfig, PriceScenarioResult } from '@/types/scenario'

  const props = defineProps<{ commodity: CommodityKey }>()

  const ZERO: PriceInputs = { gap: 0, move: 0, vol: 0 }
  const SLIDERS: { key: keyof PriceInputs; label: string; hint: string }[] = [
    { key: 'gap', label: 'Late-month close vs average', hint: 'last close against the month\'s average price' },
    { key: 'move', label: 'Last month\'s move', hint: 'change in the monthly return' },
    { key: 'vol', label: 'Recent volatility', hint: 'change in rolling and intramonth volatility' },
  ]

  const cfg = computed(() => COMMODITIES[props.commodity])
  const inputs = ref<PriceInputs>({ ...ZERO })
  const presets = ref<PricePreset[]>([])
  const ranges = ref<Record<keyof PriceInputs, [number, number]>>({ gap: [-30, 30], move: [-30, 30], vol: [-80, 200] })
  const applicable = ref<PriceScenarioConfig['applicable']>(undefined)
  const result = ref<PriceScenarioResult | null>(null)
  const error = ref<string | null>(null)
  const loading = ref(false)
  let seq = 0

  async function run() {
    const id = ++seq
    loading.value = true
    try {
      const r = await fetchPriceScenario(props.commodity, inputs.value)
      if (id !== seq) return
      result.value = r
      error.value = null
    } catch {
      if (id !== seq) return
      error.value = 'The scenario could not be scored. Check that the API is running and try again.'
    } finally {
      if (id === seq) loading.value = false
    }
  }
  const debounced = useDebounceFn(run, 200)

  watch(inputs, debounced, { deep: true })
  watch(() => props.commodity, () => {
    result.value = null
    inputs.value = { ...ZERO }
    run()
  })

  onMounted(async () => {
    run()
    try {
      const cfgResp = await fetchPresets()
      presets.value = cfgResp.scenarios
      ranges.value = cfgResp.ranges
      applicable.value = cfgResp.applicable
    } catch {
      error.value = 'Scenario presets could not be loaded.'
    }
  })

  // Only sliders that can move this commodity's model (all, until the API says otherwise).
  const sliders = computed(() => SLIDERS.filter(s => applicable.value?.[props.commodity]?.includes(s.key) ?? true))
  const isNeutral = computed(() => SLIDERS.every(s => inputs.value[s.key] === 0))
  const activePreset = computed(() =>
    presets.value.find(p => SLIDERS.every(s => p[s.key] === inputs.value[s.key]))?.id ?? null,
  )
  const delta = computed(() => (result.value ? result.value.shockProbability - result.value.baselineProbability : 0))
  const baseMonth = computed(() => (result.value ? monthLabel(toTime(result.value.snapshotMonth)) : ''))
  const noEffect = computed(() => !!result.value && !isNeutral.value && Math.abs(delta.value) < 0.05)

  const pct = (v: number) => `${v.toFixed(v < 10 ? 1 : 0)}%`
  const signed = (v: number, unit: string) => `${v > 0 ? '+' : ''}${v}${unit}`
  const deltaText = computed(() => {
    const d = delta.value
    return Math.abs(d) < 0.05 ? 'no change' : `${d > 0 ? '+' : '-'}${Math.abs(d).toFixed(1)} points`
  })

  function apply(p: PricePreset) {
    inputs.value = { gap: p.gap, move: p.move, vol: p.vol }
  }
</script>

<template>
  <section v-reveal class="ps" :aria-label="`${cfg.name} price scenarios`">
    <header class="ps-head">
      <div>
        <h3 class="ps-title">Price scenarios</h3>
        <p class="ps-sub">
          Shift the price features the {{ cfg.name }} classifier uses and see the shock probability it returns.
        </p>
      </div>
      <p v-if="baseMonth" class="ps-base label">Scenario base: {{ baseMonth }} inputs</p>
    </header>

    <div class="ps-grid">
      <div class="ps-result">
        <div class="ps-compare">
          <div class="ps-col">
            <span class="label">Baseline</span>
            <span class="figure ps-num ps-num--base">{{ result ? pct(result.baselineProbability) : 'n/a' }}</span>
          </div>
          <span class="ps-arrow" aria-hidden="true">→</span>
          <div class="ps-col">
            <span class="label">Scenario</span>
            <span class="figure ps-num" :style="{ color: cfg.color }" :class="{ 'ps-num--busy': loading }">
              {{ result ? pct(result.shockProbability) : 'n/a' }}
            </span>
          </div>
        </div>
        <div v-if="result" class="ps-meta">
          <ShockBadge :variant="result.riskLevel" />
          <span class="num ps-delta">{{ deltaText }}</span>
          <span class="num ps-thr">alert above {{ pct(result.threshold) }}</span>
        </div>
        <p v-if="noEffect" class="ps-hint">
          No change: the model does not respond to these inputs from this starting point.
        </p>
        <p v-if="error" class="ps-error" role="alert">{{ error }}</p>
      </div>

      <div class="ps-controls">
        <div class="ps-chips" role="group" aria-label="Scenario presets">
          <button
            v-for="p in presets"
            :key="p.id"
            type="button"
            class="ps-chip"
            :class="{ 'ps-chip--on': activePreset === p.id }"
            :title="p.description"
            :aria-pressed="activePreset === p.id"
            @click="apply(p)"
          >
            {{ p.label }}
          </button>
          <button type="button" class="ps-chip ps-chip--reset" :disabled="isNeutral" @click="inputs = { ...ZERO }">
            Reset
          </button>
        </div>

        <div v-for="s in sliders" :key="s.key" class="ps-slider">
          <label :for="`ps-${commodity}-${s.key}`" class="ps-slider-head">
            <span class="label">{{ s.label }}</span>
            <span class="num ps-val">{{ signed(inputs[s.key], s.key === 'vol' ? '%' : ' pts') }}</span>
          </label>
          <input
            :id="`ps-${commodity}-${s.key}`"
            v-model.number="inputs[s.key]"
            type="range"
            :min="ranges[s.key][0]"
            :max="ranges[s.key][1]"
            step="1"
            :style="{ accentColor: cfg.color }"
            :aria-describedby="`ps-${commodity}-${s.key}-h`"
          />
          <span :id="`ps-${commodity}-${s.key}-h`" class="ps-slider-hint">{{ s.hint }}</span>
        </div>
      </div>
    </div>

    <p v-if="result" class="ps-foot">
      The classifier is re-scored with {{ result.featuresMoved.length }} of its price features shifted
      ({{ result.featuresMoved.join(', ').replaceAll('_', ' ') }}); every other input stays at its {{ baseMonth }} value.
    </p>
  </section>
</template>

<style scoped>
  .ps {
    min-width: 0;
    padding: var(--s-5);
    background: var(--surface);
    border: 1px solid var(--line-2);
    border-radius: var(--r-lg);
    box-shadow: var(--shadow-1);
    color: var(--ink);
  }
  .ps-head {
    display: flex;
    flex-wrap: wrap;
    align-items: flex-start;
    justify-content: space-between;
    gap: var(--s-2) var(--s-4);
    margin-bottom: var(--s-5);
  }
  .ps-title {
    margin: 0 0 var(--s-1);
    font-family: var(--font-display);
    font-size: var(--fs-lg);
    font-weight: 600;
    letter-spacing: -0.01em;
  }
  .ps-sub {
    margin: 0;
    max-width: 52ch;
    font-size: var(--fs-sm);
    line-height: 1.5;
    color: var(--ink-2);
  }
  .ps-base {
    margin: 0;
    padding: var(--s-1) var(--s-3);
    background: var(--surface-2);
    border-radius: var(--r-pill);
    color: var(--ink-2);
    white-space: nowrap;
  }
  .ps-grid {
    display: grid;
    grid-template-columns: minmax(0, 1fr) minmax(0, 1.3fr);
    gap: var(--s-6);
  }
  .ps-compare {
    display: flex;
    align-items: flex-end;
    flex-wrap: wrap;
    gap: var(--s-4);
  }
  .ps-col {
    display: flex;
    flex-direction: column;
    gap: var(--s-2);
    min-width: 0;
  }
  .ps-num {
    font-size: var(--fs-3xl);
    font-weight: 300;
    transition: opacity var(--dur-fast) var(--ease);
  }
  .ps-num--base {
    color: var(--ink-3);
  }
  .ps-num--busy {
    opacity: 0.5;
  }
  .ps-arrow {
    padding-bottom: var(--s-2);
    font-size: var(--fs-xl);
    color: var(--ink-4);
  }
  .ps-meta {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: var(--s-2) var(--s-3);
    margin-top: var(--s-4);
    font-size: var(--fs-sm);
  }
  .ps-delta {
    font-weight: 600;
  }
  .ps-thr {
    color: var(--ink-3);
  }
  .ps-hint {
    margin: var(--s-3) 0 0;
    font-size: var(--fs-sm);
    line-height: 1.5;
    color: var(--ink-2);
  }
  .ps-error {
    margin: var(--s-3) 0 0;
    padding: var(--s-2) var(--s-3);
    background: var(--accent-tint);
    border: 1px solid var(--accent-line);
    border-radius: var(--r-sm);
    font-size: var(--fs-sm);
    color: var(--accent-ink);
  }
  .ps-controls {
    display: flex;
    flex-direction: column;
    gap: var(--s-4);
    min-width: 0;
  }
  .ps-chips {
    display: flex;
    flex-wrap: wrap;
    gap: var(--s-2);
  }
  .ps-chip {
    padding: var(--s-1) var(--s-3);
    background: var(--surface);
    border: 1px solid var(--line-2);
    border-radius: var(--r-pill);
    font: 600 var(--fs-xs) var(--font-text);
    color: var(--ink);
    cursor: pointer;
    transition:
      border-color var(--dur-fast) var(--ease),
      background-color var(--dur-fast) var(--ease),
      color var(--dur-fast) var(--ease),
      transform var(--dur-fast) var(--ease);
  }
  .ps-chip:hover:not(:disabled) {
    border-color: var(--ink-4);
  }
  .ps-chip:active:not(:disabled) {
    transform: scale(0.96);
  }
  .ps-chip:focus-visible {
    outline: none;
    box-shadow: var(--focus);
  }
  .ps-chip--on {
    background: var(--ink);
    border-color: var(--ink);
    color: var(--surface);
  }
  .ps-chip--reset {
    color: var(--ink-2);
    border-style: dashed;
  }
  .ps-chip:disabled {
    opacity: 0.45;
    cursor: default;
  }
  .ps-slider {
    display: flex;
    flex-direction: column;
    gap: var(--s-1);
  }
  .ps-slider-head {
    display: flex;
    justify-content: space-between;
    gap: var(--s-3);
  }
  .ps-val {
    font-size: var(--fs-sm);
    font-weight: 600;
  }
  .ps-slider input[type='range'] {
    width: 100%;
    margin: var(--s-1) 0;
  }
  .ps-slider-hint {
    font-size: var(--fs-xs);
    color: var(--ink-3);
  }
  .ps-foot {
    margin: var(--s-5) 0 0;
    padding-top: var(--s-3);
    border-top: 1px solid var(--line);
    font-size: var(--fs-xs);
    line-height: 1.5;
    color: var(--ink-3);
    overflow-wrap: anywhere;
  }

  @media (max-width: 820px) {
    .ps {
      padding: var(--s-4);
    }
    .ps-grid {
      grid-template-columns: minmax(0, 1fr);
      gap: var(--s-5);
    }
    .ps-num {
      font-size: var(--fs-2xl);
    }
  }
</style>
