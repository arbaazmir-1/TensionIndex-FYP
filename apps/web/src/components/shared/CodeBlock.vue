<script setup lang="ts">
  defineProps<{ code: string }>()
</script>

<template>
  <pre class="code-block">{{ code }}</pre>
</template>

<style scoped>
  /* The only place a monospace face is used. */
  .code-block {
    margin: var(--s-4) 0 0;
    padding: var(--s-4);
    background: var(--surface-2);
    border: 1px solid var(--line);
    border-radius: var(--r-md);
    font-family: var(--font-code);
    font-size: var(--fs-xs);
    line-height: 1.7;
    color: var(--ink-2);
    white-space: pre;
    overflow-x: auto;
  }
</style>
