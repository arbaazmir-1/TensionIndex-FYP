import { expressClient } from './client'
import type { EventProbSources, TensionEvent } from '@/types/events'

interface RawEvent {
  id: string
  date: string
  name: string
  type: 'conflict' | 'climate'
  region: string
  intensity: number | null
  commodity_impact: string
  impact_color: string
  ongoing: boolean
  gti_z?: number | null
  gti_assessment?: string | null
  event_mean?: number | null
  pre_mean?: number | null
  brent_prob?: number | null
  gas_prob?: number | null
  wheat_prob?: number | null
  prob_source?: EventProbSources | null
  why_text?: string | null
  start_date?: string | null
  end_date?: string | null
}

export async function fetchEvents(): Promise<TensionEvent[]> {
  const rows = await expressClient.get('api/gti/events').json<RawEvent[]>()
  return rows.map(r => ({
    id: r.id,
    date: r.date,
    name: r.name,
    type: r.type,
    region: r.region,
    intensity: r.intensity,
    commodityImpact: r.commodity_impact,
    impactColor: r.impact_color,
    ongoing: r.ongoing,
    gtiZ: r.gti_z ?? null,
    gtiAssessment: r.gti_assessment ?? null,
    eventMean: r.event_mean ?? null,
    preMean: r.pre_mean ?? null,
    brentProb: r.brent_prob ?? null,
    gasProb: r.gas_prob ?? null,
    wheatProb: r.wheat_prob ?? null,
    probSource: r.prob_source ?? null,
    whyText: r.why_text ?? null,
    startDate: r.start_date ?? null,
    endDate: r.end_date ?? null,
  }))
}
