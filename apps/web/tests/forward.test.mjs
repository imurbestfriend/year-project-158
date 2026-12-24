import test from 'node:test'
import assert from 'node:assert/strict'
import { compareOrders, outcome, swap } from '../src/api/forward.ts'

const q = { question: '2+2?', answer_a: '4', answer_b: '5' }
const prediction = {
  model: 'gemma',
  device: 'cuda',
  revision: 'v1',
  choice: 'A',
  p_a: 0.6,
  p_b: 0.2,
  p_a_given_ab: 0.75,
  p_b_given_ab: 0.25,
}

test('orders are sequential and the input is preserved', async (t) => {
  const order = []
  t.mock.method(globalThis, 'fetch', async (url, opts) => {
    assert.equal(url, '/api/forward')
    assert.equal(opts.method, 'POST')
    order.push(JSON.parse(opts.body))
    return Response.json(prediction)
  })
  const pair = await compareOrders(q, new AbortController().signal, () => order.push('second'))
  assert.deepEqual(order, [q, 'second', { question: '2+2?', answer_a: '5', answer_b: '4' }])
  assert.deepEqual(swap(swap(q)), q)
  assert.equal(outcome(pair), 'changed')
})
test('the same answer has opposite letters after a swap', () => {
  for (const choice of ['A', 'B']) {
    const other = choice === 'A' ? 'B' : 'A'
    assert.equal(outcome([{ choice }, { choice: other }]), 'same')
    assert.equal(outcome([{ choice }, { choice }]), 'changed')
    assert.equal(outcome([{ choice: 'tie' }, { choice }]), 'tie')
    assert.equal(outcome([{ choice }, { choice: 'tie' }]), 'tie')
  }
})
test('an incomplete or inconsistent pair cannot be compared', async (t) => {
  let second
  const mock = t.mock.method(globalThis, 'fetch', async () =>
    mock.mock.callCount() % 2 === 0 ? second : Response.json(prediction),
  )
  for (second of [
    Response.json({}, { status: 503 }),
    Response.json({ ...prediction, revision: 'v2' }),
    Response.json({ ...prediction, p_a_given_ab: 0.3 }),
  ]) {
    await assert.rejects(compareOrders(q, new AbortController().signal, () => {}))
  }
})
test('navigating away before the second request aborts the pair', async (t) => {
  const c = new AbortController()
  const mock = t.mock.method(globalThis, 'fetch', async () => {
    c.abort()
    return Response.json(prediction)
  })
  await assert.rejects(
    compareOrders(q, c.signal, () => {}),
    { name: 'AbortError' },
  )
  assert.equal(mock.mock.callCount(), 1)
})
