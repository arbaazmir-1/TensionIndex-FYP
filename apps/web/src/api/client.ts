import ky from 'ky'
import { API_TIMEOUT } from '@/lib/constants'

export const fastapiClient = ky.create({
  prefix: import.meta.env.VITE_FASTAPI_URL ?? 'http://localhost:8000',
  timeout: API_TIMEOUT,
  headers: { 'Content-Type': 'application/json' },
} as Parameters<typeof ky.create>[0])

export const expressClient = ky.create({
  prefix: import.meta.env.VITE_EXPRESS_URL ?? 'http://localhost:3001',
  timeout: API_TIMEOUT,
  headers: { 'Content-Type': 'application/json' },
} as Parameters<typeof ky.create>[0])
