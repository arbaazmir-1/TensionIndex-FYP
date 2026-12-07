<script setup lang="ts">
  defineProps<{
    width?: string
    height?: string
    circle?: boolean
  }>()
</script>

<template>
  <div
    :class="['skel', circle && 'skel-circle']"
    :style="{ width: width ?? '100%', height: height ?? '14px' }"
    aria-hidden="true"
  />
</template>

<style scoped>
  .skel {
    background: linear-gradient(90deg, var(--surface-3) 25%, var(--surface-2) 50%, var(--surface-3) 75%);
    background-size: 200% 100%;
    animation: shimmer 1.6s ease-in-out infinite;
    border-radius: var(--r-sm);
    flex-shrink: 0;
  }
  .skel-circle {
    border-radius: 50%;
  }
  @keyframes shimmer {
    0% {
      background-position: 200% 0;
    }
    100% {
      background-position: -200% 0;
    }
  }
</style>
