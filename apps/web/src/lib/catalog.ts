import type { Run } from '../api/lab'
import { cp3, score, swapped, control } from './research'
export const splits: Record<string, string> = {
  test_ab: 'Тест A/B',
  validation: 'Валидация',
  controls: 'Контроль',
}
export const studyLabel = (id: string) =>
  id === cp3.id ? 'CP3 · ' + id.slice(0, 6) : id.slice(0, 8)
export const training = (r: Run) => r.n_train ?? '—'
export const metrics = [
  { label: 'Согласие', value: score },
  { label: 'Смена ответа', value: (r: Run) => r.metrics[swapped] },
  { label: 'Контроль', value: (r: Run) => r.metrics[control] },
]
