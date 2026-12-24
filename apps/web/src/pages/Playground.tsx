import { Inference } from './Inference'
import '../styles/inference.css'
import { Heatmap } from '../components/Heatmap'
import { useState } from 'react'
import type { Run } from '../api/lab'
import { sweep, formatCheck, series, pct, agreement, swapped, color } from '../lib/research'
import { Panel, Tabs } from '../components/PlotPanel'
import { Chart, line, xAxis, yAxis } from '../components/Chart'
const { positions, layers } = sweep
export function Playground({ runs }: { runs: Run[] }) {
  const [mode, setMode] = useState(0)
  const all = series(runs)
  const [pos, setPos] = useState(0),
    [layer, setLayer] = useState(sweep.defaultLayer),
    [alpha, setAlpha] = useState(sweep.defaultAlpha)
  const rows = all
    .filter((r) => r.params.position === positions[pos] && r.layer === layer)
    .sort((a, b) => a.alpha! - b.alpha!)
  const current = rows.find((r) => r.alpha === alpha) ?? rows[0]
  const baseline = runs.find(
    (r) => r.study === sweep.id && r.method === 'vanilla' && r.split === 'validation',
  )
  const key = current?.alpha
  const check = current && formatCheck(current.metrics)
  return (
    <div className="play">
      <div className="titleblock">
        <h1>Playground</h1>
        <Tabs labels={['Эксперименты', 'Инференс']} index={mode} change={setMode} />
      </div>
      <div hidden={mode !== 1}>
        <Inference />
      </div>
      {mode === 0 && (
        <>
          <p className="play-caption">Нормированный CAA. Сохранённые результаты на валидации.</p>
          {!all.length ? (
            <div className="empty">
              Для экспериментов нужна серия {sweep.id} из MLflow. Инференс доступен отдельно.
            </div>
          ) : (
            <>
              <div className="playfields">
                <div>
                  Слой
                  <Tabs
                    labels={layers.map(String)}
                    index={layers.indexOf(layer)}
                    change={(i) => setLayer(layers[i])}
                  />
                </div>
                <div>
                  Позиция вмешательства
                  <Tabs labels={sweep.labels} index={pos} change={setPos} />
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
                          Сумма вероятностей A и B ниже {sweep.minMass * 100}% хотя бы в одном
                          порядке. Такой запуск исключаем при выборе параметров.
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
                    <a
                      className="runlink"
                      href={current.mlflow_url}
                      target="_blank"
                      rel="noreferrer"
                    >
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
        </>
      )}
    </div>
  )
}
