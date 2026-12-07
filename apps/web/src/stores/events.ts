import { defineStore } from 'pinia'
import { ref, computed } from 'vue'
import type { TensionEvent, EventType } from '@/types/events'
import { fetchEvents } from '@/api/events'

export const useEventsStore = defineStore('events', () => {
  const events = ref<TensionEvent[]>([])
  const activeFilter = ref<EventType | 'all'>('all')
  const loading = ref(false)
  const error = ref<string | null>(null)

  const filteredEvents = computed(() =>
    activeFilter.value === 'all'
      ? events.value
      : events.value.filter(e => e.type === activeFilter.value)
  )

  async function fetchAllEvents() {
    loading.value = true
    error.value = null
    try {
      events.value = await fetchEvents()
    } catch (err) {
      error.value = err instanceof Error ? err.message : 'Failed to load events.'
      throw err
    } finally {
      loading.value = false
    }
  }

  function setFilter(filter: EventType | 'all') {
    activeFilter.value = filter
  }

  return { events, activeFilter, filteredEvents, loading, error, fetchAllEvents, setFilter }
})
