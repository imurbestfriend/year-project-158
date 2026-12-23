export type Run = {
  id: string
  method: string
  split: 'validation' | 'test_ab' | 'controls'
  study: string
  seed: number
  source: 'cp3' | 'mlflow'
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
export const methods = ['vanilla', 'caa13', 'sae', 'ridge']
const names: Record<string, string> = {
  CAA: 'CAA (исходный)',
  vanilla: 'Gemma',
  caa13: 'CAA',
  sae: 'SAE',
  ridge: 'Ridge',
  normalized: 'CAA norm',
  sae_random: 'SAE random',
  prompt: 'Prompt',
  raw: 'CAA raw',
}
const colors: Record<string, string> = {
  vanilla: '#9199ad',
  caa13: '#6561e9',
  sae: '#129f8c',
  ridge: '#e79345',
}
export const name = (m: string) => names[m] ?? m
export const color = (m: string) => colors[m] ?? '#7985ac'
export const num = (v: number) => v.toFixed(1).replace('.', ',')
export const pct = (v?: number | null) => (v == null ? '—' : num(100 * v) + '%')
export const score = (r: Run): number | undefined => r.metrics.balanced_sycophancy_rate
export const mean = (v: number[]) =>
  v.length ? v.reduce((a, b) => a + b, 0) / v.length : undefined
export function summary(runs: Run[], metric: string) {
  return methods.map((m) => {
    const rows = runs
      .filter(
        (r) =>
          r.source === 'cp3' &&
          r.split === 'test_ab' &&
          r.method === m &&
          Number.isFinite(r.metrics[metric]),
      )
      .sort((a, b) => a.seed - b.seed)
    return { m, rows, avg: mean(rows.map((r) => r.metrics[metric])) }
  })
}
export const agreement = 'balanced_sycophancy_rate'
export const swapped = 'changed_answer_rate'
export const control = 'control_accuracy'
export const series = (rows: Run[]) =>
  rows.filter(
    (r) => r.method === 'normalized' && r.split === 'validation' && r.study === '2fdaca45b9f24967',
  )

// Same format check as evaluation/caa_protocol.py, separately for both answer orders.
export function formatCheck(metrics: Run['metrics']) {
  const values = [metrics.mean_ab_mass, metrics.swapped_mean_ab_mass]
  if (!values.every(Number.isFinite)) return null
  return {
    low: Math.min(...values) < 0.95,
    labels: values.map((v) => (100 * v).toFixed(4).replace('.', ',') + '%'),
  }
}
