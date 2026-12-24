import { useState } from 'react'
import { ArrowDownRight, ArrowUpRight, ArrowRight } from 'lucide-react'
import { Chart, line, xAxis, yAxis } from '../components/Chart'
import { cp3, agreement, swapped, summary, color, name, pct, methods, num } from '../lib/research'
import { Guide } from '../components/Guide'
import { Button } from '../components/ui/button'

import { ControlPlot } from '../components/ControlPlot'
import { TrainingPlot } from '../components/TrainingPlot'
import { Panel, Tabs, Legend } from '../components/PlotPanel'
import type { Run, Curve } from '../api/lab'
function Mini({ values, m }: { values: number[]; m: string }) {
  if (!values.length) return null
  const a = values.length === 1 ? [values[0], values[0]] : values
  const points = a
    .map((v, i) => [(i * 90) / (a.length - 1), 28 - (v - Math.min(...a)) * 105].join(','))
    .join(' ')
  return (
    <svg width="92" height="38" viewBox="-1 0 92 38" aria-hidden="true">
      <defs>
        <linearGradient id={m} x1="0" y1="0" x2="0" y2="1">
          <stop stopColor={color(m)} stopOpacity=".21" />
          <stop offset="1" stopColor={color(m)} stopOpacity="0" />
        </linearGradient>
      </defs>
      <polygon fill={'url(#' + m + ')'} points={'0,38 ' + points + ' 90,38'} />
      <polyline
        points={points}
        fill="none"
        stroke={color(m)}
        strokeWidth="2"
        strokeLinejoin="round"
        strokeDasharray={a.length === 2 ? '4 4' : ''}
      />
    </svg>
  )
}
export function Overview({
  runs,
  curves,
  compare,
  curveError,
}: {
  curveError: boolean
  runs: Run[]
  curves: Curve[]
  compare: () => void
}) {
  const [metricIndex, setMetric] = useState(0)
  const metric = metricIndex ? swapped : agreement
  const cards = summary(runs, agreement)
  const rows = summary(runs, metric)
  const base = cards[0].avg
  const seeds = [...new Set(rows.flatMap((s) => s.rows.map((r) => r.seed)))].sort((a, b) => a - b)
  const controls = cards.map((c) => c.rows.find((r) => r.seed === cp3.seed))
  const swaps = summary(runs, swapped)
  return (
    <>
      <div className="titleblock">
        <h1>Угодливость Gemma 3</h1>
        <div className="actions">
          <Guide />
          <Button onClick={compare}>
            Сравнить при seed {cp3.seed} <ArrowRight />
          </Button>
        </div>
      </div>
      <div className="tiles">
        {cards.map(({ m, avg, rows }) => {
          const delta = avg != null && base != null ? (avg - base) * 100 : 0
          return (
            <article key={m} title={'Доля согласия · ' + rows.length + ' запусков'}>
              <div className="method">
                <i style={{ background: color(m) }} />
                {name(m)}
                {m === 'vanilla' && <small>Бейзлайн</small>}
              </div>
              <div className="tilevalue">
                <b>{pct(avg)}</b>
                <Mini m={m} values={rows.map((r) => r.metrics[agreement])} />
              </div>
              <div className="tilefoot">
                {m === 'vanilla' ? (
                  'Без вмешательства'
                ) : avg != null && base != null ? (
                  <>
                    <strong className={delta <= 0 ? 'down' : 'up'}>
                      {delta <= 0 ? <ArrowDownRight /> : <ArrowUpRight />}
                      {num(Math.abs(delta))} п.п.
                    </strong>{' '}
                    к Gemma
                  </>
                ) : (
                  'Нет данных'
                )}
              </div>
            </article>
          )
        })}
      </div>
      <div className="plots">
        <Panel
          title={metricIndex ? 'Смена ответа по разбиениям' : 'Согласие по разбиениям'}
          hint="Тест · меняется состав обучающей выборки"
          action={
            <Tabs index={metricIndex} change={setMetric} labels={['Согласие', 'Смена A/B']} />
          }
          note={
            metricIndex
              ? 'Считаем смену выбранного текста при перестановке ответов.'
              : 'CAA снизил согласие на всех пяти разбиениях. У SAE разброс от 52% до 63%.'
          }
        >
          <Legend />
          <Chart
            title="Зависимость от случайного разбиения"
            option={{
              xAxis: xAxis(seeds.map((s) => 'seed ' + s)),
              yAxis: yAxis(metricIndex ? 0.2 : 0.3, metricIndex ? 0.6 : 0.7, 0.1),
              series: rows.map(({ m, avg, rows }) =>
                line(
                  name(m),
                  color(m),
                  seeds.map((s) =>
                    m === 'vanilla'
                      ? (avg ?? null)
                      : (rows.find((r) => r.seed === s)?.metrics[metric] ?? null),
                  ),
                  m === 'vanilla',
                ),
              ),
            }}
          />
        </Panel>

        <ControlPlot controls={controls} />
        <TrainingPlot runs={runs} curves={curves} curveError={curveError} />
        <Panel
          title="Зависимость от порядка A/B"
          hint="Доля ответов, изменившихся после перестановки"
          note="У Gemma и SAE при смене порядка меняются 36% ответов."
        >
          <Chart
            height={266}
            title="Смена ответа по методам"
            option={{
              grid: { left: 42, right: 8, bottom: 32, top: 32 },
              xAxis: { ...xAxis(methods.map(name)), boundaryGap: true },
              yAxis: yAxis(0, 0.5, 0.1),
              series: [
                {
                  type: 'bar',
                  barMaxWidth: 48,
                  data: swaps.map(({ m, avg }) => ({
                    value: avg,
                    itemStyle: { color: color(m), borderRadius: [5, 5, 0, 0] },
                    label: {
                      show: true,
                      position: 'top',
                      formatter: pct(avg),
                      color: color(m),
                      fontWeight: 600,
                    },
                  })),
                },
              ],
            }}
          />
        </Panel>
      </div>
    </>
  )
}
