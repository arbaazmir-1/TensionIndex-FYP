import { defineStore } from 'pinia'
import { ref } from 'vue'
import type { CommoditySummary, CommodityTimeSeries } from '@/types/commodity'
import { fetchOverviewPayload, fetchTimeSeries } from '@/api/commodity'

export const useCommodityStore = defineStore('commodity', () => {
  const summaries = ref<CommoditySummary[]>([])
  const timeSeries = ref<CommodityTimeSeries[]>([])
  const overviewGti = ref<{ score: number; conflict: number; climate: number } | null>(null)
  const errorSummaries = ref<string | null>(null)
  const errorTimeSeries = ref<string | null>(null)
  const loadingSummaries = ref(false)
  const loadingTimeSeries = ref(false)

  async function fetchSummaries() {
    loadingSummaries.value = true
    errorSummaries.value = null
    try {
      const payload = await fetchOverviewPayload()
      summaries.value = payload.summaries
      overviewGti.value = payload.gti
    } catch (error) {
      errorSummaries.value =
        error instanceof Error ? error.message : 'Failed to load overview commodity data.'
      throw error
    } finally {
      loadingSummaries.value = false
    }
  }

  async function fetchAllTimeSeries() {
    loadingTimeSeries.value = true
    errorTimeSeries.value = null
    try {
      timeSeries.value = await fetchTimeSeries()
    } catch (error) {
      errorTimeSeries.value =
        error instanceof Error ? error.message : 'Failed to load commodity price history.'
      throw error
    } finally {
      loadingTimeSeries.value = false
    }
  }

  return {
    summaries,
    timeSeries,
    overviewGti,
    errorSummaries,
    errorTimeSeries,
    loadingSummaries,
    loadingTimeSeries,
    fetchSummaries,
    fetchAllTimeSeries,
  }
})
