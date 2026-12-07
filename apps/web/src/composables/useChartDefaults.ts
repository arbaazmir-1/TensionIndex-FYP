import type { ApexOptions } from 'apexcharts'
import { TOKENS } from '@/lib/constants'

// Shared ApexCharts defaults: Helvetica ticks, hairline grid, dashed crosshair, chip tooltip.

export const CHART_FONT = "'Helvetica Neue', Helvetica, Arial, sans-serif"

const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']

/** '2026-08' or '2026-08-01' to a UTC timestamp (ms). */
export function toTime(iso: string): number {
  const [y, m = '1', d = '1'] = iso.split('-')
  return Date.UTC(Number(y), Number(m) - 1, Number(d))
}

/** UTC timestamp to 'Aug 2026'. */
export function monthLabel(t: number): string {
  const d = new Date(t)
  return `${MONTHS[d.getUTCMonth()]} ${d.getUTCFullYear()}`
}

/** Smallest 1/2/2.5/5 x 10^k step that covers `v` in at most `maxTicks` intervals from zero. */
export function niceScale(v: number, maxTicks = 5): { max: number; ticks: number } {
  if (!(v > 0)) return { max: 1, ticks: 1 }
  let mag = 10 ** Math.floor(Math.log10(v / maxTicks))
  for (;;) {
    for (const s of [1, 2, 2.5, 5]) {
      const n = Math.ceil(v / (s * mag))
      if (n <= maxTicks) return { max: Number((n * s * mag).toPrecision(12)), ticks: n }
    }
    mag *= 10
  }
}

/** Contiguous runs of equal keys, e.g. probability sources month by month. */
export function runsOf<T>(items: T[], key: (t: T) => string): { key: string; from: T; to: T }[] {
  const out: { key: string; from: T; to: T }[] = []
  for (const it of items) {
    const k = key(it)
    const last = out[out.length - 1]
    if (last && last.key === k) last.to = it
    else out.push({ key: k, from: it, to: it })
  }
  return out
}

const esc = (s: string) => s.replace(/[&<>"']/g, c => `&#${c.charCodeAt(0)};`)

export interface ChipRow {
  value: string
  name?: string
  color?: string
  dashed?: boolean
}

/** Tooltip chip: the value leads, the series name follows; every text is escaped. */
export function chipTooltip(head: string, rows: ChipRow[], foot?: string | null): string {
  const body = rows
    .map(r => {
      const key = r.color
        ? `<span class="chip-key${r.dashed ? ' dash' : ''}" style="background:${r.color};color:${r.color}"></span>`
        : ''
      const name = r.name ? `<span class="chip-name">${esc(r.name)}</span>` : ''
      return `<div class="chip-row">${key}<span class="chip-val">${esc(r.value)}</span>${name}</div>`
    })
    .join('')
  const tail = foot ? `<div class="chip-foot">${esc(foot)}</div>` : ''
  return `<div class="chip"><div class="chip-head">${esc(head)}</div>${body}${tail}</div>`
}

const axisLabels = {
  style: { colors: TOKENS.ink3, fontFamily: CHART_FONT, fontSize: '12px', fontWeight: 400 },
}

/** Datetime x-axis: years on long ranges, months on short ones. */
export const timeAxis = {
  type: 'datetime' as const,
  labels: {
    ...axisLabels,
    datetimeUTC: true,
    datetimeFormatter: { year: 'yyyy', month: "MMM 'yy", day: 'dd MMM' },
  },
}

export function useChartDefaults() {
  const baseOptions = {
    chart: {
      width: '100%',
      redrawOnParentResize: true,
      redrawOnWindowResize: true,
      background: 'transparent',
      fontFamily: CHART_FONT,
      foreColor: TOKENS.ink3,
      toolbar: { show: false },
      zoom: { enabled: false },
      parentHeightOffset: 0,
      // Draw-in animation is set once for every chart in ApexChart.vue.
    },
    grid: {
      borderColor: TOKENS.line,
      strokeDashArray: 0,
      xaxis: { lines: { show: false } },
      yaxis: { lines: { show: true } },
      padding: { top: 0, right: 8, bottom: 0, left: 8 },
    },
    xaxis: {
      labels: axisLabels,
      axisBorder: { show: true, color: TOKENS.line2, height: 1 },
      axisTicks: { show: false },
      crosshairs: {
        show: true,
        width: 1,
        position: 'front',
        stroke: { color: TOKENS.ink4, width: 1, dashArray: 3 },
      },
      tooltip: { enabled: false },
    },
    yaxis: { labels: axisLabels },
    tooltip: {
      theme: 'light',
      style: { fontFamily: CHART_FONT, fontSize: '12px' },
      marker: { show: false },
    },
    markers: { size: 0, strokeColors: TOKENS.surface, strokeWidth: 2, hover: { size: 5 } },
    states: { hover: { filter: { type: 'none' } }, active: { filter: { type: 'none' } } },
    legend: { show: false },
    dataLabels: { enabled: false },
  } satisfies ApexOptions

  return { baseOptions }
}
