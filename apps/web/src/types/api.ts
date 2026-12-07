export interface ApiError {
  message: string
  status?: number
}

/** One Granger test on stationary inputs (default spec, predictor -> commodity direction). */
export interface GrangerResult {
  commodity: 'brent' | 'wheat' | 'gas'
  exogVariable: string
  label?: string
  channel?: string
  lag: number
  fStatistic: number | null
  pValue: number
  pValueFdr: number
  validatedFdr: boolean
  xTransform?: string
  yTransform?: string
  nObs?: number
  /** Test specification; the API serves 'default' (stationary inputs) */
  spec?: string | null
  /** Optional, when both directions are served: 'x_to_y' | 'y_to_x' */
  direction?: string | null
}
