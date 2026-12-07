import { defineStore } from 'pinia'
import { ref } from 'vue'
import {
  fetchArimaMetrics,
  fetchClassifierMetrics,
  fetchForecastEvaluation,
  fetchShapImportance,
  type ArimaMetricsRow,
  type ClassifierMetricsRow,
  type ForecastEvaluation,
  type ShapRow,
} from '@/api/arima'
import { fetchManifest, type Manifest } from '@/api/manifest'

export const useArimaStore = defineStore('arima', () => {
  const arimaMetrics = ref<ArimaMetricsRow[]>([])
  const classifierMetrics = ref<Record<string, ClassifierMetricsRow>>({})
  const shapImportance = ref<ShapRow[]>([])
  const forecastEvaluation = ref<ForecastEvaluation>({})
  /** The raw manifest; panels for sections it lacks render nothing. */
  const manifest = ref<Manifest>({})

  const loading = ref(false)
  const error = ref<string | null>(null)

  async function fetchAll() {
    if (arimaMetrics.value.length) return
    loading.value = true
    error.value = null
    try {
      const [arima, clf, shap, fe, man] = await Promise.all([
        fetchArimaMetrics(),
        fetchClassifierMetrics(),
        fetchShapImportance('oil'),
        fetchForecastEvaluation().catch(() => ({}) as ForecastEvaluation),
        fetchManifest().catch(() => ({}) as Manifest),
      ])
      arimaMetrics.value = arima
      classifierMetrics.value = clf
      shapImportance.value = shap
      forecastEvaluation.value = fe
      manifest.value = man
    } catch (e) {
      error.value = e instanceof Error ? e.message : 'Failed to load model metrics'
    } finally {
      loading.value = false
    }
  }

  return { arimaMetrics, classifierMetrics, shapImportance, forecastEvaluation, manifest, loading, error, fetchAll }
})
