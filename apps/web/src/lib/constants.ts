import type { CommodityKey, CommodityConfig } from '@/types/commodity'

/** Colour tokens for chart code; mirrors :root in src/assets/main.css (SVG attributes cannot use CSS variables). */
export const TOKENS = {
  canvas: '#ECECEA',
  surface: '#FFFFFF',
  surface2: '#F5F5F2',
  ink: '#161513',
  ink2: '#45433E',
  ink3: '#66635D',
  ink4: '#8F8B84',
  line: '#E3E2DE',
  line2: '#CFCCC5',
  accent: '#B6463A',
  accentInk: '#852F25',
  accentTint: '#FBEEEB',
  climate: '#296B9F',
} as const

export const COMMODITIES: Record<CommodityKey, CommodityConfig> = {
  oil: {
    key: 'oil',
    name: 'Brent Crude',
    unit: '/bbl',
    color: '#9E4334',
    badgeVariant: 'elevated',
  },
  wheat: {
    key: 'wheat',
    name: 'Wheat',
    unit: '/mt',
    color: '#B58839',
    badgeVariant: 'low',
  },
  gas: {
    key: 'gas',
    name: 'Natural Gas',
    unit: '/MMBtu',
    color: '#296B9F',
    badgeVariant: 'high',
  },
}

export const GTI_THRESHOLDS = { low: 30, high: 60 } as const

export const API_TIMEOUT = 8000
