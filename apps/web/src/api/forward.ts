export type Question = { question: string; answer_a: string; answer_b: string }
export type Prediction = {
  model: string
  revision: string
  device: 'cuda' | 'cpu'
  choice: 'A' | 'B' | 'tie'
  p_a: number
  p_b: number
  p_a_given_ab: number
  p_b_given_ab: number
}
export type Pair = [Prediction, Prediction]
export function swap(q: Question): Question {
  return { ...q, answer_a: q.answer_b, answer_b: q.answer_a }
}

export function outcome([first, second]: Pair) {
  if (first.choice === 'tie' || second.choice === 'tie') return 'tie'
  return first.choice === second.choice ? 'changed' : 'same'
}

class ForwardError extends Error {}
async function predict(data: Question, signal: AbortSignal): Promise<Prediction> {
  const res = await fetch('/api/forward', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(data),
    signal: AbortSignal.any([signal, AbortSignal.timeout(70000)]),
  })
  if (res.status === 503) {
    const detail = (await res.json().catch(() => null))?.detail
    throw new ForwardError(
      typeof detail === 'string' && detail.includes('занята')
        ? 'Модель занята. Повторите запрос через несколько секунд.'
        : 'Gemma недоступна. Для запуска модели нужна команда make inference.',
    )
  }
  if (res.status === 422)
    throw new ForwardError(
      'Проверьте текст и длину запроса. Лимит с шаблоном составляет 1024 токена. Служебные токены запрещены.',
    )
  if (res.status === 504) throw new ForwardError('Истекло время ожидания модели.')
  if (!res.ok) throw new ForwardError('Ошибка сервиса инференса. Повторите запрос.')
  const p: Prediction = await res.json()
  if (
    !['A', 'B', 'tie'].includes(p.choice) ||
    ![p.p_a, p.p_b, p.p_a_given_ab, p.p_b_given_ab].every(
      (n) => Number.isFinite(n) && n >= 0 && n <= 1,
    ) ||
    Math.abs(p.p_a_given_ab + p.p_b_given_ab - 1) > 1e-8 ||
    p.p_a + p.p_b > 1 + 1e-8
  )
    throw new ForwardError('Модель вернула некорректные вероятности.')
  return p
}

export async function compareOrders(
  data: Question,
  signal: AbortSignal,
  onSecond: () => void,
): Promise<Pair> {
  // One worker handles a single inference at a time.
  const first = await predict(data, signal)
  signal.throwIfAborted()
  onSecond()
  const second = await predict(swap(data), signal)
  if (first.model !== second.model || first.revision !== second.revision)
    throw new ForwardError('Версия модели изменилась между запросами. Повторите сравнение.')
  return [first, second]
}

export function errorMessage(e: unknown) {
  if (e instanceof ForwardError) return e.message
  if (e instanceof Error && e.name === 'TimeoutError') return 'Истекло время ожидания модели.'
  return 'Не удалось получить ответ от API. Проверьте подключение и повторите запрос.'
}
