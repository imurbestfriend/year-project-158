import test from 'node:test'
import assert from 'node:assert/strict'
import { agreement, summary, series, pct } from '../src/data.ts'
import { readFileSync } from 'node:fs'
const data = JSON.parse(
  readFileSync(
    new URL('../../../research/experiments/results/cp3-624673ca8ba44888.json', import.meta.url),
  ),
).validation_and_test.map((r) => ({ ...r, source: 'cp3', metrics: r }))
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

import { formatCheck } from '../src/data.ts'
test('format check keeps near-one values precise and checks both orders', () => {
  const check = (a, b) => formatCheck({ mean_ab_mass: a, swapped_mean_ab_mass: b })
  assert.equal(check(0.999990949, 0.99999217).labels[0], '99,9991%')
  assert.equal(check(0.95, 0.95).low, false)
  assert.equal(check(0.999, 0.94).low, true)
  assert.equal(check(0.93, 0.999).low, true)
  assert.equal(check(0.999, undefined), null)
})
