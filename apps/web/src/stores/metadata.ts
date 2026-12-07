import { defineStore } from 'pinia'
import { ref } from 'vue'
import type { ModelMeta } from '@/types/scenario'
import { fetchModelMetadata } from '@/api/metadata'
import { FRONTEND_TO_MANIFEST_KEY } from '@/api/manifest'

export const useMetadataStore = defineStore('metadata', () => {
  const metadata = ref<Record<string, ModelMeta>>({})
  const loading = ref(false)
  const error = ref<string | null>(null)

  async function fetchAll() {
    if (Object.keys(metadata.value).length > 0) return
    loading.value = true
    error.value = null
    try {
      metadata.value = await fetchModelMetadata()
    } catch (err) {
      error.value = err instanceof Error ? err.message : 'Failed to load model metadata.'
    } finally {
      loading.value = false
    }
  }

  function getForCommodity(frontendKey: 'oil' | 'wheat' | 'gas'): ModelMeta | null {
    // the API keys its entries by pipeline name (brent / wheat / natgas), the router by oil / wheat / gas
    const internalKey = FRONTEND_TO_MANIFEST_KEY[frontendKey] ?? frontendKey
    return metadata.value[internalKey] ?? metadata.value[frontendKey] ?? null
  }

  return { metadata, loading, error, fetchAll, getForCommodity }
})
