export type CommodityKey = 'oil' | 'wheat' | 'gas'
export type BadgeVariant = 'low' | 'elevated' | 'high'

export interface CommodityConfig {
  key: CommodityKey
  name: string
  unit: string
  color: string
  badgeVariant: BadgeVariant
}

export interface CommoditySummary {
  key: CommodityKey
  price: number
  change30d: number
  shockProbability: number
  sparkline: number[]
  riskLevel: BadgeVariant
}

export interface CommodityTimeSeries {
  key: CommodityKey
  labels: string[]
  prices: number[]
}
