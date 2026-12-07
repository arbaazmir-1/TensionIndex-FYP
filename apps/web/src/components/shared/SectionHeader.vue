<script setup lang="ts">
  defineProps<{ title: string; subtitle?: string }>()
</script>

<template>
  <div class="section-header">
    <h2 class="section-title">{{ title }}</h2>
    <p v-if="subtitle" class="section-sub">{{ subtitle }}</p>
  </div>
</template>

<style scoped>
  .section-header {
    min-width: 0;
  }
  .section-title {
    font-family: var(--font-display);
    font-size: 18px;
    font-weight: 700;
    letter-spacing: -0.015em;
    line-height: 1.3;
    color: var(--ink);
  }
  .section-sub {
    margin-top: 4px;
    font-size: var(--fs-sm);
    line-height: 1.5;
    color: var(--ink-3);
    max-width: 96ch;
  }
</style>
