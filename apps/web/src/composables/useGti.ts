import { computed } from 'vue'
import { useGtiStore } from '@/stores/gti'
import type { RiskLevel } from '@/types/prediction'
import { GTI_THRESHOLDS } from '@/lib/constants'

export function useGti() {
  const store = useGtiStore()

  const compositeScore = computed<number | null>(() => store.composite?.score ?? null)
  const conflictScore = computed<number | null>(() => store.composite?.conflict.score ?? null)
  const climateScore = computed<number | null>(() => store.composite?.climate.score ?? null)

  const riskLevel = computed<RiskLevel>(() => {
    const s = compositeScore.value
    if (s === null) return 'low'
    if (s >= GTI_THRESHOLDS.high) return 'high'
    if (s >= GTI_THRESHOLDS.low) return 'elevated'
    return 'low'
  })

  const riskLabel = computed(() => {
    const map: Record<RiskLevel, string> = { low: 'LOW', elevated: 'ELEVATED', high: 'HIGH' }
    return map[riskLevel.value]
  })

  const asOfDate = computed(() => store.composite?.asOfDate ?? '')
  const conflictAboveP95 = computed(() => store.composite?.conflictAboveReference ?? false)
  const conflictAboveReference = conflictAboveP95
  const historicalMax = computed(() => store.composite?.historicalMax ?? 0)
  const method = computed(() => store.composite?.method ?? null)
  const coverageEnd = computed(() => store.composite?.coverageEnd ?? null)
  const methodNote = computed(() => store.composite?.note ?? null)
  const nCountries = computed(() => store.composite?.nCountries ?? null)
  const nStableCountries = computed(() => store.composite?.nStableCountries ?? null)
  const corrWithTime = computed(() => store.composite?.corrWithTime ?? null)
  const estimated = computed(() => store.composite?.estimated ?? false)
  const estimate = computed(() => store.composite?.estimate ?? null)
  const referenceYears = computed(() => store.composite?.referenceYears ?? '2018-2019')
  const nRegions = computed(() => store.composite?.nRegions ?? null)
  const longRun = computed(() => store.composite?.longRun ?? null)

  return {
    compositeScore,
    conflictScore,
    climateScore,
    riskLevel,
    riskLabel,
    asOfDate,
    conflictAboveP95,
    conflictAboveReference,
    historicalMax,
    method,
    coverageEnd,
    methodNote,
    nCountries,
    nStableCountries,
    corrWithTime,
    estimated,
    estimate,
    referenceYears,
    nRegions,
    longRun,
    composite: computed(() => store.composite),
    timeline: computed(() => store.timeline),
    gtiLoading: computed(() => store.loadingComposite),
    gtiError: computed(() => store.errorComposite),
  }
}
