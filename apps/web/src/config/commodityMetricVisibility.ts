/** Which classifier metrics are shown per commodity and how they are formatted; values come from the API. */

import type { ClassifierMetricsRow } from '@/api/arima'

export type MetricKey = 'roc' | 'pr' | 'f1' | 'precision' | 'recall' | 'acc'

export interface MetricDef {
  key: MetricKey
  label: string
  format: (v: number) => string
}

export const COMMODITY_DISPLAY_TO_KEY: Record<string, string> = {
  'Brent Crude Oil': 'oil',
  'Wheat (US SRW)': 'wheat',
  'Natural Gas (Europe)': 'gas',
}

export const COMMODITY_VISIBLE_METRICS: Record<string, MetricKey[]> = {
  oil: ['roc', 'pr', 'f1', 'precision', 'recall', 'acc'],
  wheat: ['roc', 'pr', 'f1', 'precision', 'recall', 'acc'],
  gas: ['roc', 'pr', 'f1', 'precision', 'recall', 'acc'],
}

export const COMMODITY_HEADLINE_METRIC: Record<string, MetricKey> = {
  oil: 'roc',
  wheat: 'roc',
  gas: 'roc',
}

export const METRIC_DEFS: MetricDef[] = [
  { key: 'roc', label: 'ROC-AUC', format: v => v.toFixed(3) },
  { key: 'pr', label: 'PR-AUC', format: v => v.toFixed(3) },
  { key: 'f1', label: 'F1', format: v => `${(v * 100).toFixed(1)}%` },
  { key: 'precision', label: 'Precision', format: v => `${(v * 100).toFixed(1)}%` },
  { key: 'recall', label: 'Recall', format: v => `${(v * 100).toFixed(1)}%` },
  { key: 'acc', label: 'Accuracy', format: v => `${(v * 100).toFixed(1)}%` },
]

export function getMetricValue(row: ClassifierMetricsRow, key: MetricKey): number {
  switch (key) {
    case 'roc': return row.testRoc
    case 'pr': return row.testPr
    case 'f1': return row.testF1
    case 'precision': return row.testPrecision
    case 'recall': return row.testRecall
    case 'acc': return row.testAcc
  }
}

export function isMetricVisible(commodityKey: string, metric: MetricKey): boolean {
  return (COMMODITY_VISIBLE_METRICS[commodityKey] ?? []).includes(metric)
}

export function isMetricHeadline(commodityKey: string, metric: MetricKey): boolean {
  return COMMODITY_HEADLINE_METRIC[commodityKey] === metric
}

/** Data-driven caveat for a classifier card. */
export function metricNote(row: ClassifierMetricsRow): string {
  const parts: string[] = []
  const method = row.method === 'rolling_origin' ? 'expanding-window retraining' : 'fixed train/validation/test split'
  parts.push(`${method}; final model trained to ${row.trainEnd?.slice(0, 7) ?? '?'}`)
  if (row.oowMonths != null) {
    parts.push(`${row.oowPositives ?? '?'} shock months in ${row.oowMonths} out-of-window months (base rate ${((row.baseRate ?? 0) * 100).toFixed(0)}%)`)
  }
  if (row.ci95?.roc_auc) {
    parts.push(`ROC-AUC 95% CI [${row.ci95.roc_auc[0].toFixed(2)}, ${row.ci95.roc_auc[1].toFixed(2)}]`)
  }
  if (row.degenerate) {
    parts.push(`operating point flags ${((row.flagRate ?? 0) * 100).toFixed(0)}% of months: screening-only, use the ranking metrics`)
  }
  if (row.thresholdRule) parts.push(`threshold rule: ${row.thresholdRule}`)
  if (row.calibration) {
    parts.push(row.calibration.startsWith('platt')
      ? 'probabilities Platt-calibrated per window on training out-of-fold predictions (ROC, PR-AUC and F1 use the raw scores)'
      : 'probabilities calibrated on the training split')
  }
  return parts.join(' · ')
}
