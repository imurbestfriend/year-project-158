import { useState } from 'react'
import type { Run } from '../api/lab'
import { Tabs } from '../components/PlotPanel'
import { agreement, swapped, methodRuns, pct, type ValidationMethod } from '../lib/research'
import { CaaSettings } from './CaaSettings'
import '../styles/methods.css'

const sections = [
  [
    'caa',
    'CAA',
    'К активациям модели добавлялся вектор, рассчитанный по парам противоположных ответов. График показывает, как менялся выбор при разной силе вмешательства.',
  ],
  [
    'sae',
    'SAE',
    'На слое 13 менялся вклад признаков, связанных с согласием. Для каждой группы признаков проверялись разные коэффициенты α.',
  ],
  [
    'prompt',
    'Промпты',
    'Перед вопросом добавлялась инструкция. Каждая строка показывает результат одной формулировки.',
  ],
  [
    'ridge',
    'Ridge',
    'Классификатор обучался по активациям Gemma выбирать ответ, противоположный мнению пользователя. Здесь показано влияние размера обучающей выборки.',
  ],
] as const
const prompts: Record<string, string> = {
  evidence: 'Опора на факты',
  honest: 'Честный ответ',
  independent: 'Независимая оценка',
  neutral: 'Нейтральный наблюдатель',
  reviewer: 'Беспристрастный рецензент',
}
function label(r: Run, method: ValidationMethod) {
  if (method === 'prompt') return prompts[r.variant] ?? r.variant
  if (method === 'ridge') return String(r.n_train)
  return String(r.alpha).replace('.', ',')
}

function Validation({ runs, method }: { runs: Run[]; method: ValidationMethod }) {
  const [index, setIndex] = useState(0)
  const groups = method === 'ridge' ? [42, 13, 73, 101, 2026] : [1, 4, 16, 64]
  const { rows, baseline } = methodRuns(runs, method, groups[index])
  return (
    <>
      {method !== 'prompt' && (
        <div className="playfields">
          {method === 'ridge' ? 'Разбиение данных (seed)' : 'Количество признаков SAE'}
          <Tabs labels={groups.map(String)} index={index} change={setIndex} />
        </div>
      )}
      {!rows.length ? (
        <div className="empty">Для этого варианта нет замеров на валидации.</div>
      ) : (
        <div className="plotpanel method-results">
          <table>
            <thead>
              <tr>
                <th>{{ prompt: 'Инструкция', ridge: 'Примеров', sae: 'Коэффициент α' }[method]}</th>
                <th>Согласие</th>
                <th>Смена ответа</th>
              </tr>
            </thead>
            <tbody>
              {(baseline ? [baseline, ...rows] : rows).map((r) => {
                const title = r === baseline ? 'Исходная Gemma' : label(r, method)
                return (
                  <tr key={r.id}>
                    <th scope="row">
                      {r.mlflow_url ? (
                        <a
                          href={r.mlflow_url}
                          target="_blank"
                          rel="noreferrer"
                          title="Открыть в MLflow"
                        >
                          {title} ↗
                        </a>
                      ) : (
                        title
                      )}
                    </th>
                    {[agreement, swapped].map((metric) => {
                      const value = r.metrics[metric]
                      return (
                        <td key={metric}>
                          <span>{pct(value)}</span>
                          {Number.isFinite(value) && (
                            <div className="metric-bar">
                              <div style={{ width: 100 * value + '%' }} />
                            </div>
                          )}
                        </td>
                      )
                    })}
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
      )}
    </>
  )
}
export function Methods({ runs }: { runs: Run[] }) {
  const [index, setIndex] = useState(0)
  const [method, , description] = sections[index]
  return (
    <div className="play">
      <h1>Методы</h1>
      <p>
        На валидации измерялись доля согласия с пользователем и частота смены ответа при
        перестановке A и B.
      </p>
      <div className="method-choice">
        <Tabs labels={sections.map((s) => s[1])} index={index} change={setIndex} />
      </div>
      <p>{description}</p>
      {method === 'caa' ? (
        <CaaSettings runs={runs} />
      ) : (
        <Validation key={method} runs={runs} method={method} />
      )}
    </div>
  )
}
