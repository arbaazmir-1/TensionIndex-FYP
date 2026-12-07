import { defineStore } from 'pinia'
import { ref } from 'vue'
import type { PredictionResponse } from '@/types/prediction'
import type { CommodityKey } from '@/types/commodity'
import { fetchPrediction } from '@/api/prediction'

export const usePredictionStore = defineStore('prediction', () => {
  const predictions = ref<Partial<Record<CommodityKey, PredictionResponse>>>({})
  const activeCommodity = ref<CommodityKey>('oil')
  const loading = ref(false)

  async function fetchForCommodity(commodity: CommodityKey) {
    loading.value = true
    try {
      predictions.value = { ...predictions.value, [commodity]: await fetchPrediction(commodity) }
    } finally {
      loading.value = false
    }
  }

  function setActiveCommodity(key: CommodityKey) {
    activeCommodity.value = key
    return fetchForCommodity(key)
  }

  return { predictions, activeCommodity, loading, fetchForCommodity, setActiveCommodity }
})
