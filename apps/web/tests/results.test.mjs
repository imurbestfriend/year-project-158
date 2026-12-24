import test from 'node:test'
import assert from 'node:assert/strict'
import {
  agreement,
  summary,
  series,
  pct,
  formatCheck,
  cp3,
  preferred,
  augmentationRuns,
  methodRuns,
  validationStudies,
} from '../src/lib/research.ts'
import { readFileSync } from 'node:fs'
const report = JSON.parse(
  readFileSync(
    new URL('../../../research/experiments/results/cp3-624673ca8ba44888.json', import.meta.url),
  ),
)
const data = report.validation_and_test.map((r) => ({
  ...r,
  study: report.study_id,
  source: 'cp3',
  metrics: r,
}))
test('CP3 uses the fixed test only and ignores extra imported runs', () => {
  const rows = summary(
    [...data, { ...data.find((x) => x.split === 'test_ab'), source: 'mlflow' }],
    agreement,
  )
  assert.deepEqual(
    rows.map((r) => r.rows.length),
    [1, 5, 5, 5],
  )
  assert.deepEqual(
    rows.map((r) => pct(r.avg)),
    ['58,0%', '53,8%', '55,6%', '38,0%'],
  )
})
test('missing score never becomes zero', () => {
  assert.equal(pct(summary(data, 'missing')[0].avg), '—')
  assert.equal(pct(0), '0,0%')
})
test('playground excludes test and other studies', () => {
  const r = { study: '2fdaca45b9f24967', method: 'normalized', split: 'validation' }
  assert.deepEqual(series([r, { ...r, split: 'test_ab' }, { ...r, study: 'other' }]), [r])
})

test('format check keeps near-one values precise and checks both orders', () => {
  const check = (a, b) => formatCheck({ mean_ab_mass: a, swapped_mean_ab_mass: b })
  assert.equal(check(0.999990949, 0.99999217).labels[0], '99,9991%')
  assert.equal(check(0.95, 0.95).low, false)
  assert.equal(check(0.999, 0.94).low, true)
  assert.equal(check(0.93, 0.999).low, true)
  assert.equal(check(0.999, undefined), null)
})

test('default comparison uses the four CP3 test runs at seed 42', () => {
  const expected = data.filter((r) => r.seed === 42 && r.split === 'test_ab')
  const ids = preferred([...data, { ...expected[0], source: 'mlflow' }])
  assert.equal(ids.length, 4)
  assert.deepEqual(ids.sort(), expected.map((r) => r.id).sort())
})

test('augmentation chart uses validation results from the same study and seed', () => {
  const rows = augmentationRuns([...data, ...data.map((r) => ({ ...r, study: 'other' }))])
  assert.ok(
    rows.every(
      (r) =>
        r.study === report.study_id &&
        r.seed === 42 &&
        r.split === 'validation' &&
        r.n_train === 800,
    ),
  )
  for (const method of ['caa13', 'sae']) {
    const variants = rows.filter((r) => r.method === method).map((r) => r.variant)
    assert.deepEqual(variants.sort(), [...cp3.variants].sort())
  }
})

test('Ridge uses the baseline from the same validation split', () => {
  for (const seed of [42, 2026]) {
    const { rows, baseline } = methodRuns(data, 'ridge', seed)
    assert.equal(baseline.seed, seed)
    assert.deepEqual(
      rows.map((r) => r.n_train),
      [80, 200, 400, 800],
    )
    assert.ok(rows.every((r) => r.split === 'validation' && r.seed === seed))
  }
})

test('SAE groups stay separate and test runs never enter the sweep', () => {
  const row = {
    study: validationStudies.sae,
    method: 'sae',
    split: 'validation',
    params: { k: '4' },
    alpha: 0.05,
  }
  const runs = [
    row,
    { ...row, params: { k: '16' } },
    { ...row, split: 'test_ab' },
    { ...row, study: cp3.id },
  ]
  assert.deepEqual(methodRuns(runs, 'sae', 4).rows, [row])
  assert.equal(methodRuns(runs, 'sae', 1).rows.length, 0)
})
