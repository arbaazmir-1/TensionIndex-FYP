<script setup lang="ts">
  import { computed, onMounted } from 'vue'
  import { useEventsStore } from '@/stores/events'
  import type { EventType } from '@/types/events'
  import PageHeader from '@/components/layout/PageHeader.vue'
  import EventDot from '@/components/shared/EventDot.vue'

  const store = useEventsStore()

  const filters: { label: string; value: EventType | 'all' }[] = [
    { label: 'All', value: 'all' },
    { label: 'Conflict', value: 'conflict' },
    { label: 'Climate', value: 'climate' },
  ]

  const span = computed(() => {
    const y = store.events.map(e => e.date.slice(0, 4)).sort()
    return y.length ? ` · ${y[0]}-${y[y.length - 1]}` : ''
  })

  onMounted(() => {
    void store.fetchAllEvents().catch(() => {
      // Error is stored in Pinia state for UI rendering.
    })
  })
</script>

<template>
  <div class="animate-fade-up">
    <PageHeader :eyebrow="`ACLED + EM-DAT${span}`" title="Event Explorer">
      <div class="tabs" role="tablist" aria-label="Event type">
        <button
          v-for="f in filters"
          :key="f.value"
          class="tab"
          role="tab"
          :aria-selected="store.activeFilter === f.value"
          @click="store.setFilter(f.value)"
        >
          {{ f.label }}
        </button>
      </div>
    </PageHeader>

    <section class="card table-card" v-reveal>
      <table class="data-table">
        <thead>
          <tr>
            <th>Date</th>
            <th>Event</th>
            <th>Type</th>
            <th>Region</th>
            <th>Intensity</th>
            <th>Price move</th>
          </tr>
        </thead>
        <tbody>
          <template v-if="store.loading">
            <tr v-for="i in 6" :key="`loading-${i}`">
              <td colspan="6">
                <div class="row-skel" />
              </td>
            </tr>
          </template>
          <tr v-else-if="store.error">
            <td colspan="6" class="empty">
              Failed to load events: {{ store.error }}
            </td>
          </tr>
          <tr v-else-if="store.filteredEvents.length === 0">
            <td colspan="6" class="empty">
              No events available.
            </td>
          </tr>
          <template v-else>
            <tr v-for="ev in store.filteredEvents" :key="ev.id">
              <td class="date-cell">{{ ev.date }}</td>
              <td class="strong">{{ ev.name }}</td>
              <td>
                <span class="pill pill--plain type-pill">
                  <EventDot :type="ev.type" />{{ ev.type.toUpperCase() }}
                </span>
              </td>
              <td>{{ ev.region }}</td>
              <td>
                <div class="intensity">
                  <div
                    class="meter"
                    :class="ev.type"
                    role="meter"
                    :aria-valuenow="ev.intensity ?? 0"
                    aria-valuemin="0"
                    aria-valuemax="100"
                    :aria-label="`Intensity ${ev.intensity}`"
                  >
                    <div class="meter-fill" :style="{ width: `${ev.intensity ?? 0}%` }" />
                  </div>
                  <span class="num intensity-val">{{ ev.intensity }}</span>
                </div>
              </td>
              <td class="impact">
                {{ ev.commodityImpact }}
              </td>
            </tr>
          </template>
        </tbody>
      </table>
    </section>
  </div>
</template>

<style scoped>
  .table-card {
    padding: var(--s-2) var(--s-5) var(--s-3);
    overflow-x: auto;
  }
  .data-table td {
    padding-top: 14px;
    padding-bottom: 14px;
  }
  .date-cell {
    color: var(--ink-3);
    font-variant-numeric: tabular-nums;
    white-space: nowrap;
  }
  .type-pill {
    gap: 6px;
    padding-left: 6px;
  }
  .type-pill :deep(.event-dot) {
    margin-top: 0;
    width: 7px;
    height: 7px;
  }
  .intensity {
    display: flex;
    align-items: center;
    gap: var(--s-3);
  }
  .meter {
    width: 72px;
    height: 6px;
    border-radius: var(--r-pill);
    overflow: hidden;
    background: var(--surface-2);
    box-shadow: inset 0 0 0 1px var(--line);
  }
  .meter-fill {
    height: 100%;
    border-radius: var(--r-pill);
    background: var(--accent);
  }
  .meter.climate .meter-fill {
    background: var(--climate);
  }
  .intensity-val {
    font-weight: 600;
    color: var(--ink);
    min-width: 3ch;
  }
  .impact {
    color: var(--ink);
    white-space: pre-wrap;
  }
  .row-skel {
    height: 12px;
    border-radius: var(--r-xs);
    background: var(--surface-3);
  }
</style>
