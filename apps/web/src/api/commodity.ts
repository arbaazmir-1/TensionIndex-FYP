import { fastapiClient, expressClient } from './client'
import type { CommoditySummary, CommodityTimeSeries } from '@/types/commodity'

interface OverviewCommodity {
  commodity: string
  latest_price: number
  change_30d_pct: number
  shock_probability: number
  elevated: boolean
}

interface OverviewResponse {
  commodities: OverviewCommodity[]
  gti: {
    gti: number
    conflict_sub: number
    climate_sub: number
  }
}

export interface OverviewPayload {
  summaries: CommoditySummary[]
  gti: {
    score: number
    conflict: number
    climate: number
  }
}

const COMM_KEY_MAP: Record<string, 'oil' | 'wheat' | 'gas'> = {
  brent: 'oil',
  oil: 'oil',
  wheat: 'wheat',
  gas: 'gas',
  natgas: 'gas',
}

function toRiskLevel(prob: number): 'low' | 'elevated' | 'high' {
  const pct = prob * 100
  if (pct >= 60) return 'high'
  if (pct >= 35) return 'elevated'
  return 'low'
}

export async function fetchOverviewPayload(): Promise<OverviewPayload> {
  const resp = await fastapiClient.get('api/overview').json<OverviewResponse>()

  return {
    summaries: resp.commodities.map(c => ({
      key: COMM_KEY_MAP[c.commodity] ?? (c.commodity as 'oil' | 'wheat' | 'gas'),
      price: c.latest_price,
      change30d: c.change_30d_pct,
      shockProbability: Math.round(c.shock_probability * 100),
      sparkline: [],
      riskLevel: toRiskLevel(c.shock_probability),
    })),
    gti: {
      score: resp.gti.gti,
      conflict: resp.gti.conflict_sub,
      climate: resp.gti.climate_sub,
    },
  }
}

interface PriceRow {
  date: string
  price: number
}

async function fetchPricesForCommodity(commodity: string): Promise<PriceRow[]> {
  return expressClient.get(`api/prices/${commodity}`).json<PriceRow[]>()
}

export async function fetchTimeSeries(): Promise<CommodityTimeSeries[]> {
  const [brent, wheat, gas] = await Promise.all([
    fetchPricesForCommodity('brent'),
    fetchPricesForCommodity('wheat'),
    fetchPricesForCommodity('gas'),
  ])
  return [
    { key: 'oil', labels: brent.map(r => r.date), prices: brent.map(r => r.price) },
    { key: 'wheat', labels: wheat.map(r => r.date), prices: wheat.map(r => r.price) },
    { key: 'gas', labels: gas.map(r => r.date), prices: gas.map(r => r.price) },
  ]
}
