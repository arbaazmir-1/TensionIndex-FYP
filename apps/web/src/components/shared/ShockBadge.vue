<script setup lang="ts">
  import type { BadgeVariant } from '@/types/commodity'

  defineProps<{ variant: BadgeVariant; label?: string }>()

  const LABELS: Record<BadgeVariant, string> = { low: 'LOW', elevated: 'ELEVATED', high: 'HIGH' }
  // Escalation by fill, one accent: neutral, accent tint, solid accent. Always labelled.
  const TONE: Record<BadgeVariant, string> = { low: '', elevated: 'pill--attention', high: 'pill--alert' }
</script>

<template>
  <span :class="['pill', TONE[variant]]">{{ label ?? LABELS[variant] }}</span>
</template>
