import { fastapiClient } from './client'
import type { CommodityKey } from '@/types/commodity'
import type { PriceInputs, PriceScenarioConfig, PriceScenarioResult } from '@/types/scenario'

export function fetchPriceScenario(commodity: CommodityKey, inputs: PriceInputs): Promise<PriceScenarioResult> {
  return fastapiClient.post('api/price-scenario', { json: { commodity, ...inputs } }).json<PriceScenarioResult>()
}

export function fetchPresets(): Promise<PriceScenarioConfig> {
  return fastapiClient.get('api/scenarios').json<PriceScenarioConfig>()
}
