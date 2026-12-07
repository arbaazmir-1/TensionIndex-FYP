<script setup lang="ts">
  defineProps<{
    eyebrow: string
    title: string
  }>()
</script>

<template>
  <header class="page-header">
    <div class="page-heading">
      <p class="page-eyebrow label">{{ eyebrow }}</p>
      <h1 class="page-title">{{ title }}</h1>
    </div>
    <div class="page-actions">
      <slot />
    </div>
  </header>
</template>

<style scoped>
  .page-header {
    display: flex;
    align-items: flex-end;
    justify-content: space-between;
    gap: var(--s-5);
    flex-wrap: wrap;
    padding-bottom: var(--s-5);
    margin-bottom: var(--s-6);
    border-bottom: 1px solid var(--line-2);
  }
  .page-heading {
    min-width: 0;
  }
  .page-eyebrow {
    margin-bottom: var(--s-3);
  }
  .page-title {
    font-family: var(--font-display);
    font-size: 44px;
    font-weight: 700;
    letter-spacing: -0.035em;
    line-height: 1.05;
    color: var(--ink);
  }
  .page-actions {
    display: flex;
    align-items: center;
    gap: var(--s-4);
    flex-wrap: wrap;
    padding-bottom: 4px;
  }
  .page-actions:empty {
    display: none;
  }
</style>
