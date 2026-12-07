import { fastapiClient } from './client'
import type { PredictionResponse } from '@/types/prediction'
import type { CommodityKey } from '@/types/commodity'

export function fetchPrediction(commodity: CommodityKey): Promise<PredictionResponse> {
  return fastapiClient.post('predict', { json: { commodity } }).json<PredictionResponse>()
}
