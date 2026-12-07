import { expressClient } from './client'
import type { ModelMeta } from '@/types/scenario'

export async function fetchModelMetadata(): Promise<Record<string, ModelMeta>> {
  return expressClient.get('api/model-metadata').json<Record<string, ModelMeta>>()
}
