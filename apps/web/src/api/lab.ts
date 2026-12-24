export type Run = {
  id: string
  method: string
  split: 'validation' | 'test_ab' | 'controls'
  study: string
  seed: number
  source: 'cp3' | 'mlflow' | 'demo'
  layer: number | null
  alpha: number | null
  feature: number | null
  variant: string
  n_train: number | null
  dataset_version: string
  params: Record<string, string>
  metrics: Record<string, number>
  mlflow_url: string | null
}
export type Curve = { method: string; n_train: number; mean: number; runs: number }

const root = '/api/lab/'
const timeout = 9000
async function get<T>(key: string): Promise<T> {
  const res = await fetch(root + key, {
    cache: 'no-store',
    signal: AbortSignal.timeout(timeout),
  })
  if (!res.ok) throw Error(res.statusText)
  return res.json()
}

export const fetchRuns = () => get<Run[]>('runs')
export const fetchCurves = () => get<Curve[]>('learning-curves')
export class InvalidSelection extends Error {}
export async function compareRuns(ids: string[], signal: AbortSignal): Promise<Run[]> {
  const res = await fetch(root + 'compare', {
    method: 'POST',
    body: JSON.stringify({ ids }),
    headers: { 'Content-Type': 'application/json' },
    signal: AbortSignal.any([signal, AbortSignal.timeout(timeout)]),
  })
  if (res.status === 422) throw new InvalidSelection('Выберите одну серию и выборку.')
  if (!res.ok) throw Error(res.statusText)
  return res.json()
}
