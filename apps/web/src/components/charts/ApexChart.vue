<script setup lang="ts">
  import { computed, onBeforeUnmount, ref, watch } from 'vue'
  import ApexCharts, { type ApexOptions } from 'apexcharts'
  import { useIntersectionObserver, usePreferredReducedMotion } from '@vueuse/core'

  // Thin ApexCharts wrapper: passes options and series through untouched (keeps formatter functions),
  // draws once when first scrolled into view, and never animates updates.
  const props = withDefaults(
    defineProps<{
      type: NonNullable<ApexOptions['chart']>['type']
      options: ApexOptions
      series: unknown[]
      height?: number | string
    }>(),
    { height: 'auto' }
  )

  const el = ref<HTMLDivElement | null>(null)
  let chart: ApexCharts | null = null
  let ready: Promise<unknown> = Promise.resolve()
  const reduced = usePreferredReducedMotion()

  const draw = computed(() =>
    reduced.value === 'reduce'
      ? { enabled: false }
      : {
          enabled: true,
          speed: 600,
          easing: 'easeout' as const,
          animateGradually: { enabled: false },
          dynamicAnimation: { enabled: false },
        }
  )

  const config = (): ApexOptions => ({
    ...props.options,
    chart: { width: '100%', ...props.options.chart, type: props.type, height: props.height, animations: draw.value },
    series: props.series as ApexOptions['series'],
  })

  const { stop } = useIntersectionObserver(
    el,
    ([e]) => {
      if (!e?.isIntersecting || chart || !el.value) return
      stop()
      chart = new ApexCharts(el.value, config())
      ready = chart.render()
    },
    { rootMargin: '0px 0px 80px 0px' }
  )

  watch(
    () => [props.options, props.series, props.height, props.type],
    async () => {
      await ready
      await chart?.updateOptions(config(), true, false, false)
    }
  )

  onBeforeUnmount(() => {
    stop()
    chart?.destroy()
    chart = null
  })

  const minHeight = computed(() => (/^\d+(\.\d+)?$/.test(String(props.height)) ? `${props.height}px` : undefined))
</script>

<template>
  <div ref="el" class="vue-apexcharts" :style="{ minHeight }" />
</template>
