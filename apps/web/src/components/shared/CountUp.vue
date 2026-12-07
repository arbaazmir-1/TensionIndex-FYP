<script setup lang="ts">
  import { computed, ref, watch } from 'vue'
  import { useIntersectionObserver, usePreferredReducedMotion, useTransition } from '@vueuse/core'

  // Counts the first number in `text` up from zero once, when first seen; always ends on `text` exactly.
  const props = defineProps<{ text: string }>()

  const el = ref<HTMLElement | null>(null)
  const seen = ref(false)
  const state = ref<'pending' | 'running' | 'done'>(usePreferredReducedMotion().value === 'reduce' ? 'done' : 'pending')
  const target = ref(0)
  const eased = useTransition(target, {
    duration: 900,
    transition: [0.22, 1, 0.36, 1],
    onFinished: () => (state.value = 'done'),
  })

  const parsed = computed(() => {
    const m = /^(.*?)(\d+(?:\.\d+)?)(.*)$/s.exec(props.text)
    return m ? { pre: m[1], n: Number(m[2]), dec: (m[2].split('.')[1] ?? '').length, post: m[3] } : null
  })

  const { stop } = useIntersectionObserver(el, ([e]) => e?.isIntersecting && (seen.value = true))
  watch(seen, v => v && stop())

  watch(
    [seen, parsed],
    ([s, p]) => {
      if (state.value === 'done' || !s || !p) return
      if (p.n === 0) return void (state.value = 'done')
      state.value = 'running'
      target.value = p.n
    },
    { immediate: true }
  )

  const shown = computed(() => {
    const p = parsed.value
    if (!p || state.value === 'done') return props.text
    return `${p.pre}${eased.value.toFixed(p.dec)}${p.post}`
  })
</script>

<template>
  <span ref="el"
    ><span class="sr-only">{{ text }}</span
    ><span aria-hidden="true">{{ shown }}</span></span
  >
</template>
