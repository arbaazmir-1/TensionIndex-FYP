<script setup lang="ts">
  import type { EventType } from '@/types/events'

  defineProps<{ type: EventType }>()
</script>

<template>
  <span
    class="event-dot"
    :style="{ background: type === 'conflict' ? 'var(--accent)' : 'var(--climate)' }"
    aria-hidden="true"
  />
</template>

<style scoped>
  .event-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    flex-shrink: 0;
    margin-top: 6px;
  }
</style>
