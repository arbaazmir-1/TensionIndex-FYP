import { defineStore } from 'pinia'
import { ref } from 'vue'
import type { GtiComposite, GtiTimePoint } from '@/types/gti'
import type { GrangerResult } from '@/types/api'
import {
  fetchGti,
  fetchGtiTimeline,
  fetchGrangerResults,
  fetchValidatedGrangerResults,
} from '@/api/gti'

export const useGtiStore = defineStore('gti', () => {
  const composite = ref<GtiComposite | null>(null)
  const timeline = ref<GtiTimePoint[]>([])
  const longRun = ref<GtiTimePoint[]>([])
  const grangerResults = ref<GrangerResult[]>([])
  const validatedGrangerResults = ref<GrangerResult[]>([])
  const errorComposite = ref<string | null>(null)
  const errorTimeline = ref<string | null>(null)
  const errorGranger = ref<string | null>(null)
  const loadingComposite = ref(false)
  const loadingTimeline = ref(false)
  const loadingGranger = ref(false)

  async function fetchComposite() {
    loadingComposite.value = true
    errorComposite.value = null
    try {
      composite.value = await fetchGti()
    } catch (error) {
      errorComposite.value = error instanceof Error ? error.message : 'Failed to load GTI score.'
      throw error
    } finally {
      loadingComposite.value = false
    }
  }

  async function fetchTimeline() {
    loadingTimeline.value = true
    errorTimeline.value = null
    try {
      const t = await fetchGtiTimeline()
      timeline.value = t.global
      longRun.value = t.africaLongRun
    } catch (error) {
      errorTimeline.value = error instanceof Error ? error.message : 'Failed to load GTI timeline.'
      throw error
    } finally {
      loadingTimeline.value = false
    }
  }

  async function fetchGranger() {
    loadingGranger.value = true
    errorGranger.value = null
    try {
      const [fullRows, validatedRows] = await Promise.all([
        fetchGrangerResults(),
        fetchValidatedGrangerResults(),
      ])
      grangerResults.value = fullRows
      validatedGrangerResults.value = validatedRows
    } catch (error) {
      errorGranger.value =
        error instanceof Error ? error.message : 'Failed to load Granger causality results.'
      throw error
    } finally {
      loadingGranger.value = false
    }
  }

  return {
    composite,
    timeline,
    longRun,
    grangerResults,
    validatedGrangerResults,
    errorComposite,
    errorTimeline,
    errorGranger,
    loadingComposite,
    loadingTimeline,
    loadingGranger,
    fetchComposite,
    fetchTimeline,
    fetchGranger,
  }
})
