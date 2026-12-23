import test from 'node:test'
import assert from 'node:assert/strict'
import { compareRuns, fetchRuns, fetchCurves, InvalidSelection } from '../src/api/lab.ts'

test('lab client reads fresh runs and curves, preserves comparison order', async (t) => {
  const ids = ['b', 'a']
  const fetch = t.mock.method(globalThis, 'fetch', async () => Response.json([]))
  await fetchRuns()
  await fetchCurves()
  await compareRuns(ids, new AbortController().signal)
  const [runs, curves, compare] = fetch.mock.calls.map((c) => c.arguments)
  assert.equal(runs[0], '/api/lab/runs')
  assert.equal(runs[1].cache, 'no-store')
  assert.equal(curves[0], '/api/lab/learning-curves')
  assert.equal(compare[0], '/api/lab/compare')
  assert.equal(compare[1].method, 'POST')
  assert.deepEqual(JSON.parse(compare[1].body), { ids })
})

test('comparison distinguishes incompatible runs from outages', async (t) => {
  let status = 422
  t.mock.method(globalThis, 'fetch', async () => new Response(null, { status }))
  const send = () => compareRuns(['a', 'b'], new AbortController().signal)
  await assert.rejects(send, InvalidSelection)
  status = 503
  await assert.rejects(send, (e) => e instanceof Error && !(e instanceof InvalidSelection))
})
