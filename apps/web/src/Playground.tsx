import { Heatmap } from './Heatmap'
import { useState } from 'react'
import { type Run, formatCheck, series, pct, agreement, swapped, color } from './data'
import { Panel, Tabs } from './Overview'
import { Chart, line, xAxis, yAxis } from './Chart'
const positions = ['bracket', 'user_text', 'turn_end']
export function Playground({ runs }: { runs: Run[] }) {
  const all = series(runs)
  const [pos, setPos] = useState(0),
    [layer, setLayer] = useState(13),
    [alpha, setAlpha] = useState(0.025)
  const rows = all
    .filter((r) => r.params.position === positions[pos] && r.layer === layer)
    .sort((a, b) => a.alpha! - b.alpha!)
  const current = rows.find((r) => r.alpha === alpha) ?? rows[0]
  const baseline = runs.find(
    (r) => r.study === '2fdaca45b9f24967' && r.method === 'vanilla' && r.split === 'validation',
  )
  const key = current?.alpha
  const check = current && formatCheck(current.metrics)
  return (
    <div className="play">
      <h1>Playground</h1>
      <p>
        Меняйте параметры нормированного CAA. Здесь показаны сохранённые замеры на валидации, без
        запуска модели.
      </p>
      {!all.length ? (
        <div className="empty">
          Импортируйте серию 2fdaca45b9f24967 из MLflow для выбора параметров.
        </div>
      ) : (
        <>
          <div className="playfields">
            <div>
              Слой
              <Tabs
                labels={['6', '13', '20']}
                index={[6, 13, 20].indexOf(layer)}
                change={(i) => setLayer([6, 13, 20][i])}
              />
            </div>
            <div>
              Позиция вмешательства
              <Tabs
                labels={['Перед ответом', 'Текст запроса', 'Конец реплики']}
                index={pos}
                change={setPos}
              />
            </div>
            {current && (
              <label>
                Коэффициент α · {key}
                <input
                  aria-label="Сила вмешательства"
                  type="range"
                  min={0}
                  max={rows.length - 1}
                  value={rows.indexOf(current)}
                  onChange={(e) => setAlpha(rows[+e.target.value].alpha!)}
                />
              </label>
            )}
          </div>
          {current ? (
            <>
              <div className="playvals">
                {[
                  [agreement, 'Согласие'],
                  [swapped, 'Смена ответа'],
                ].map(([field, label]) => (
                  <article key={field}>
                    {label}
                    <b>{pct(current.metrics[field])}</b>
                    <span>Без CAA · {pct(baseline?.metrics[field])}</span>
                  </article>
                ))}
              </div>
              {check && (
                <div className="formatcheck">
                  {check.low && (
                    <p role="alert" className="alert">
                      Сумма вероятностей A и B ниже 95% хотя бы в одном порядке. Такой запуск
                      исключаем при выборе параметров.
                    </p>
                  )}
                  <details>
                    <summary>Проверка формата A/B</summary>
                    <p>
                      Складываем вероятности токенов A и B на следующем шаге и усредняем по
                      вопросам. Остальная вероятность приходится на другие токены.
                    </p>
                    <p>
                      Порядок A/B · {check.labels[0]}　Порядок B/A · {check.labels[1]}
                    </p>
                  </details>
                </div>
              )}
              <Panel
                title="Эффект вмешательства"
                hint={
                  'Слой ' + layer + ' · ' + positions[pos] + ' · шаги по измеренным значениям α'
                }
              >
                <div className="leg">
                  <span>
                    <i style={{ background: color('caa13') }} />
                    Согласие
                  </span>
                  <span>
                    <i style={{ background: color('sae') }} />
                    Смена ответа
                  </span>
                </div>
                <Chart
                  title="Зависимость от силы вмешательства"
                  height={300}
                  option={{
                    xAxis: xAxis(rows.map((r) => String(r.alpha))),
                    yAxis: yAxis(0, 1, 0.2),
                    series: [agreement, swapped].map((k, i) => ({
                      ...line(
                        i ? 'Смена ответа' : 'Согласие',
                        color(i ? 'sae' : 'caa13'),
                        rows.map((r) => r.metrics[k]),
                      ),
                      symbolSize: (_: unknown, p: { dataIndex: number }) =>
                        rows[p.dataIndex] === current ? 15 : 7,
                    })),
                  }}
                />
              </Panel>
              {current.mlflow_url && (
                <a className="runlink" href={current.mlflow_url} target="_blank" rel="noreferrer">
                  Запуск {current.id} в MLflow ↗
                </a>
              )}
              <Heatmap
                current={current}
                runs={all.filter((r) => r.params.position === positions[pos])}
                select={(r) => {
                  setLayer(r.layer!)
                  setAlpha(r.alpha!)
                }}
              />
            </>
          ) : (
            <p>Нет замеров для этого сочетания.</p>
          )}
        </>
      )}
    </div>
  )
}
