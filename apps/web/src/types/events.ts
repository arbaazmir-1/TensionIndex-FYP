export type EventType = 'conflict' | 'climate'

/** Which prediction rows the event probability was averaged over, per commodity. */
export type ProbSource = 'oow' | 'in_sample' | 'live' | 'unavailable'
export type EventProbSources = Partial<Record<'brent' | 'gas' | 'wheat', ProbSource | string>>

export interface TensionEvent {
  id: string
  date: string
  name: string
  type: EventType
  region: string
  intensity: number | null
  commodityImpact: string
  impactColor: string
  ongoing?: boolean
  // GTI analysis fields
  gtiZ?: number | null
  gtiAssessment?: string | null
  eventMean?: number | null
  preMean?: number | null
  brentProb?: number | null
  gasProb?: number | null
  wheatProb?: number | null
  /** Per-commodity provenance of the three probabilities above (written by the serve_data stage). */
  probSource?: EventProbSources | null
  whyText?: string | null
  startDate?: string | null
  endDate?: string | null
}
