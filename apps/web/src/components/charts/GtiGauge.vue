<script setup lang="ts">
  import ArcGauge from './ArcGauge.vue'
  import { GTI_THRESHOLDS } from '@/lib/constants'

  defineProps<{ score: number | null }>()
</script>

<template>
  <ArcGauge
    :value="score"
    :thresholds="[GTI_THRESHOLDS.low, GTI_THRESHOLDS.high]"
    :aria-label="score !== null ? `Global Tension Index ${score} of 100` : 'Global Tension Index offline'"
  >
    <span v-if="score === null" class="label">OFFLINE</span>
    <slot />
  </ArcGauge>
</template>
