import express from 'express'
import cors from 'cors'
import { readFileSync, existsSync } from 'fs'
import { fileURLToPath } from 'url'
import { dirname, join } from 'path'

const __dirname = dirname(fileURLToPath(import.meta.url))
const DATA = join(__dirname, 'data')

// Load pre-computed data

function loadJSON(name) {
  return JSON.parse(readFileSync(join(DATA, name), 'utf8'))
}

const GTI_LIVE_PATH  = join(__dirname, '..', '..', 'outputs', 'metrics', 'gti_live.json')
// { global: rows from 2018, africa_long_run: rows from 2003 }
const gtiSeries      = existsSync(GTI_LIVE_PATH)
  ? JSON.parse(readFileSync(GTI_LIVE_PATH, 'utf8'))
  : loadJSON('gti.json')
const gtiRows        = gtiSeries.global ?? []
const mapSeries      = fn => Object.fromEntries(Object.entries(gtiSeries).map(([k, rows]) => [k, rows.map(fn)]))
const grangerRows    = loadJSON('granger.json')
const eventsData     = loadJSON('events.json')
const modelMetadata  = loadJSON('model_metadata.json')
const prices         = loadJSON('prices.json')
const featureSeed    = loadJSON('feature_seed.json')

// App

const app = express()
app.use(cors())
app.use(express.json())

// GET /api/gti
app.get('/api/gti', (_req, res) => {
  res.json(mapSeries(r => ({
    date:         r.date,
    gti:          r.gti,
    gti_raw:      r.gti_raw,
    conflict_sub: r.conflict_sub,
    climate_sub:  r.climate_sub,
    n_countries:  r.n_countries ?? null,
    estimated:    r.estimated ?? false,
    source:       r.source ?? null,
  })))
})

// GET /api/gti/timeline
app.get('/api/gti/timeline', (_req, res) => {
  res.json(mapSeries(r => ({ date: r.date, score: r.gti, estimated: r.estimated ?? false })))
})

// GET /api/gti/events
app.get('/api/gti/events', (_req, res) => {
  res.json(eventsData)
})

// GET /api/gti/weights
app.get('/api/gti/weights', (_req, res) => {
  const anyMeta = Object.values(modelMetadata)[0] ?? {}
  res.json({
    weights: { conflict: 0.6, disaster: 0.4 },
    note: 'Conflict sub-score = fatalities per covered country-month on a fixed country set, scaled to a fixed reference range (global: ACLED countries covered since 2018, 2018-2019 reference; africa_long_run: 46 countries covered since 2003, 2003-2019 reference). Disaster sub-score from EM-DAT deaths and affected, 2003-2019 reference.',
    series: Object.keys(gtiSeries),
    coverage_end: gtiRows.length ? gtiRows[gtiRows.length - 1].date : null,
    feature_coverage_end: anyMeta.feature_coverage_end ?? null,
    gti_mean: gtiRows.length ? gtiRows.reduce((s, r) => s + r.gti, 0) / gtiRows.length : 0,
  })
})

// GET /api/granger?validated_fdr=true
app.get('/api/granger', (req, res) => {
  const filterValidated = req.query.validated_fdr === 'true'
  const rows = filterValidated ? grangerRows.filter(r => r.validated_fdr) : grangerRows
  res.json(rows)
})

// GET /api/prices/:commodity   (brent | gas | wheat)
app.get('/api/prices/:commodity', (req, res) => {
  const { commodity } = req.params
  const rows = prices[commodity]
  if (!rows) return res.status(404).json({ error: `Unknown commodity: ${commodity}` })
  res.json(rows)
})

// GET /api/model-metadata
app.get('/api/model-metadata', (_req, res) => {
  res.json(modelMetadata)
})

// GET /api/feature-seed
app.get('/api/feature-seed', (_req, res) => {
  res.json(featureSeed)
})

// Health check
app.get('/health', (_req, res) => res.json({ status: 'ok', gti_rows: gtiRows.length }))

const PORT = process.env.PORT ?? 3001
app.listen(PORT, () => {
  console.log(`Express backend  →  http://localhost:${PORT}`)
  console.log(`  GTI rows:       ${gtiRows.length}`)
  console.log(`  Granger rows:   ${grangerRows.length}`)
  console.log(`  Events:         ${eventsData.length}`)
  console.log(`  Price series:   brent=${prices.brent.length}, gas=${prices.gas.length}, wheat=${prices.wheat.length}`)
})
