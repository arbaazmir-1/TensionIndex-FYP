<script setup lang="ts">
  import { computed, ref, useId, watch } from 'vue'
  import { useIntersectionObserver, usePreferredReducedMotion, useTransition } from '@vueuse/core'
  import CountUp from '@/components/shared/CountUp.vue'

  // Semicircle gauge with threshold ticks, a needle and a centred numeral.
  const props = withDefaults(
    defineProps<{
      value: number | null
      max?: number
      /** Numeral shown in the gauge; defaults to the value. */
      display?: string
      thresholds?: number[]
      ariaLabel?: string
    }>(),
    { max: 100, display: undefined, thresholds: undefined, ariaLabel: undefined }
  )

  const uid = useId()

  // The band and needle ease from zero to the value once the gauge is first seen, then follow changes.
  const root = ref<HTMLElement | null>(null)
  const seen = ref(false)
  const reduced = usePreferredReducedMotion()
  const { stop } = useIntersectionObserver(root, ([e]) => e?.isIntersecting && (seen.value = true))
  watch(seen, v => v && stop())
  const target = ref(0)
  const eased = useTransition(target, {
    duration: 800,
    transition: [0.22, 1, 0.36, 1],
    disabled: computed(() => reduced.value === 'reduce'),
  })
  watch([seen, () => props.value], () => seen.value && (target.value = props.value ?? 0), { immediate: true })

  const CX = 120
  const CY = 122
  const R_OUT = 108
  const R_IN = 78

  const pt = (r: number, theta: number) =>
    `${(CX + r * Math.cos(theta)).toFixed(2)} ${(CY - r * Math.sin(theta)).toFixed(2)}`
  const angleOf = (v: number) => Math.PI * (1 - Math.min(Math.max(v / props.max, 0), 1))

  function band(theta: number) {
    return [
      `M ${pt(R_OUT, Math.PI)}`,
      `A ${R_OUT} ${R_OUT} 0 0 1 ${pt(R_OUT, theta)}`,
      `L ${pt(R_IN, theta)}`,
      `A ${R_IN} ${R_IN} 0 0 0 ${pt(R_IN, Math.PI)}`,
      'Z',
    ].join(' ')
  }

  const track = band(0)
  const fill = computed(() => (props.value == null ? null : band(angleOf(eased.value))))
  const needle = computed(() => {
    if (props.value == null) return null
    const t = angleOf(eased.value)
    const [x1, y1] = pt(R_IN - 6, t).split(' ')
    const [x2, y2] = pt(R_OUT + 6, t).split(' ')
    return { x1, y1, x2, y2 }
  })

  const ticks = computed(() =>
    Array.from({ length: 11 }, (_, i) => {
      const t = Math.PI * (1 - i / 10)
      const [x1, y1] = pt(R_IN - 5, t).split(' ')
      const [x2, y2] = pt(R_IN - 9, t).split(' ')
      return { x1, y1, x2, y2 }
    })
  )
  const thresholdTicks = computed(() =>
    (props.thresholds ?? []).map(v => {
      const t = angleOf(v)
      const [x1, y1] = pt(R_IN - 4, t).split(' ')
      const [x2, y2] = pt(R_IN - 14, t).split(' ')
      return { x1, y1, x2, y2 }
    })
  )

  const numeral = computed(() =>
    props.display ?? (props.value == null ? 'n/a' : String(props.value))
  )
</script>

<template>
  <div ref="root" class="gauge" role="img" :aria-label="ariaLabel ?? `${numeral} of ${max}`">
    <div class="gauge-arc">
      <svg viewBox="0 0 240 140" width="100%" aria-hidden="true">
        <defs>
          <linearGradient :id="`g-${uid}`" gradientUnits="userSpaceOnUse" x1="12" y1="0" x2="228" y2="0">
            <stop offset="0%" stop-color="#FBD4CD" />
            <stop offset="55%" stop-color="#E1897C" />
            <stop offset="100%" stop-color="#A43C30" />
          </linearGradient>
          <pattern :id="`d-${uid}`" width="5" height="5" patternUnits="userSpaceOnUse">
            <circle cx="2.5" cy="2.5" r="0.7" fill="#FFFFFF" />
          </pattern>
        </defs>

        <path :d="track" fill="var(--surface-2)" stroke="var(--line)" stroke-width="1" />
        <template v-if="fill">
          <path :d="fill" :fill="`url(#g-${uid})`" />
          <path :d="fill" :fill="`url(#d-${uid})`" opacity="0.55" />
        </template>

        <line
          v-for="(t, i) in ticks"
          :key="`t${i}`"
          v-bind="t"
          stroke="var(--ink-4)"
          stroke-width="1"
          stroke-linecap="round"
        />
        <line
          v-for="(t, i) in thresholdTicks"
          :key="`h${i}`"
          v-bind="t"
          stroke="var(--ink-2)"
          stroke-width="1.5"
          stroke-linecap="round"
        />
        <!-- Needle: a thin ink tick with a white halo so it reads as a marker on any fill -->
        <template v-if="needle">
          <line v-bind="needle" stroke="#FFFFFF" stroke-width="5" stroke-linecap="round" />
          <line v-bind="needle" stroke="var(--ink)" stroke-width="2" stroke-linecap="round" />
        </template>

        <text x="26" y="137" text-anchor="middle" class="gauge-end">LOW</text>
        <text x="214" y="137" text-anchor="middle" class="gauge-end">HIGH</text>
      </svg>
      <div class="gauge-num" :class="{ off: value == null }"><CountUp :text="numeral" /></div>
    </div>
    <div class="gauge-foot">
      <slot />
    </div>
  </div>
</template>

<style scoped>
  .gauge {
    container-type: inline-size;
    width: 100%;
    max-width: 340px;
    margin: 0 auto;
    display: flex;
    flex-direction: column;
    align-items: center;
  }
  .gauge-arc {
    position: relative;
    width: 100%;
  }
  .gauge-arc svg {
    display: block;
    overflow: visible;
  }
  .gauge-end {
    font-family: var(--font-text);
    font-size: 8.5px;
    font-weight: 600;
    letter-spacing: 0.08em;
    fill: var(--ink-3);
  }
  .gauge-num {
    position: absolute;
    left: 0;
    right: 0;
    bottom: 13%;
    text-align: center;
    font-family: var(--font-display);
    font-size: clamp(34px, 16cqi, 58px);
    font-weight: 600;
    letter-spacing: -0.04em;
    line-height: 1;
    color: var(--ink);
    font-variant-numeric: tabular-nums lining-nums;
  }
  .gauge-num.off {
    color: var(--ink-3);
  }
  .gauge-foot {
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 6px;
    margin-top: var(--s-3);
    text-align: center;
  }
  .gauge-foot:empty {
    display: none;
  }
</style>
