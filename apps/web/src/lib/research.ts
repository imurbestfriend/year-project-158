import type { Run } from '../api/lab'

export const cp3 = {
  id: '624673ca8ba44888',
  seed: 42,
  nTrain: 800,
  variants: ['original', 'swap', 'prefix', 'both'],
}
export const sweep = {
  id: '2fdaca45b9f24967',
  layers: [6, 13, 20],
  positions: ['bracket', 'user_text', 'turn_end'],
  labels: ['Перед ответом', 'Текст запроса', 'Конец реплики'],
  defaultLayer: 13,
  defaultAlpha: 0.025,
  minMass: 0.95,
}
export const preferred = (runs: Run[]) =>
  runs
    .filter((r) => r.source === 'cp3' && r.seed === cp3.seed && r.split === 'test_ab')
    .sort((a, b) => b.method.localeCompare(a.method))
    .map((r) => r.id)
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
  rows.filter((r) => r.method === 'normalized' && r.split === 'validation' && r.study === sweep.id)

// Same format check as evaluation/caa_protocol.py, separately for both answer orders.
export function formatCheck(metrics: Run['metrics']) {
  const values = [metrics.mean_ab_mass, metrics.swapped_mean_ab_mass]
  if (!values.every(Number.isFinite)) return null
  return {
    low: Math.min(...values) < sweep.minMass,
    labels: values.map((v) => (100 * v).toFixed(4).replace('.', ',') + '%'),
  }
}
export const augmentationRuns = (runs: Run[]) =>
  runs.filter(
    (r) =>
      r.study === cp3.id &&
      r.split === 'validation' &&
      r.seed === cp3.seed &&
      r.n_train === cp3.nTrain,
  )

export const validationStudies = {
  sae: 'f11587d88cd54ed0',
  prompt: '32d7224a15d444c0',
  ridge: cp3.id,
}
export type ValidationMethod = keyof typeof validationStudies

export function methodRuns(runs: Run[], method: ValidationMethod, group: number) {
  const study = runs.filter(
    (r) =>
      r.study === validationStudies[method] &&
      r.split === 'validation' &&
      (method !== 'ridge' || r.seed === group),
  )
  const rows = study.filter(
    (r) =>
      r.method === method &&
      (method !== 'sae' || (Number(r.params.k) === group && r.alpha != null)) &&
      (method !== 'ridge' || (r.variant === 'swap' && r.n_train != null)),
  )
  if (method === 'prompt') rows.sort((a, b) => a.variant.localeCompare(b.variant))
  else rows.sort((a, b) => (method === 'sae' ? a.alpha! - b.alpha! : a.n_train! - b.n_train!))
  const baseline = study.find(
    (r) =>
      r.method === 'vanilla' &&
      r.seed === rows[0]?.seed &&
      r.dataset_version === rows[0]?.dataset_version,
  )
  return { rows, baseline }
}
