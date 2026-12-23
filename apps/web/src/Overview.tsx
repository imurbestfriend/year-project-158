import { useState, type ReactNode } from 'react'
import { ArrowDownRight, ArrowUpRight, ArrowRight, Info } from 'lucide-react'
import { Chart, line, xAxis, yAxis } from './Chart'
import {
  type Run,
  agreement,
  control,
  swapped,
  summary,
  color,
  name,
  pct,
  methods,
  num,
} from './data'
import { Guide } from './Guide'
import { Button } from './components/ui/button'

export type Curve = { method: string; n_train: number; mean: number; runs: number }
export function Panel({
  title,
  hint,
  action,
  children,
  note,
}: {
  title: string
  hint: string
  action?: ReactNode
  children: ReactNode
  note?: string
}) {
  return (
    <section className="plotpanel">
      <div className="panelhead">
        <div>
          <h2>{title}</h2>
          <p>{hint}</p>
        </div>
        {action}
      </div>
      {children}
      {note && (
        <div className="note">
          <Info size={14} />
          {note}
        </div>
      )}
    </section>
  )
}
export function Tabs({
  labels,
  index,
  change,
}: {
  labels: string[]
  index: number
  change: (i: number) => void
}) {
  return (
    <div className="switch">
      {labels.map((label, i) => (
        <button key={label} aria-pressed={index === i} onClick={() => change(i)}>
          {label}
        </button>
      ))}
    </div>
  )
}
export function Legend({ items = methods }: { items?: string[] }) {
  return (
    <div className="leg">
      {items.map((m) => (
        <span key={m}>
          <i style={{ background: color(m) }} />
          {name(m)}
        </span>
      ))}
    </div>
  )
}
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
  const [augment, setAugment] = useState(0)
  const variants = ['original', 'swap', 'prefix', 'both']
  const aug = runs.filter(
    (r) =>
      r.study === '624673ca8ba44888' &&
      r.seed === 42 &&
      r.split === 'validation' &&
      r.n_train === 800,
  )
  const [quality, setQuality] = useState(0)
  const metric = metricIndex ? swapped : agreement
  const cards = summary(runs, agreement)
  const rows = summary(runs, metric)
  const base = cards[0].avg
  const seeds = [...new Set(rows.flatMap((s) => s.rows.map((r) => r.seed)))].sort((a, b) => a - b)
  const controls = cards.map((c) => c.rows.find((r) => r.seed === 42))
  const sizes = [...new Set(curves.map((r) => r.n_train))].sort((a, b) => a - b)
  const swaps = summary(runs, swapped)
  return (
    <>
      <div className="titleblock">
        <h1>Угодливость Gemma 3</h1>
        <div className="actions">
          <Guide />
          <Button onClick={compare}>
            Сравнить при seed 42 <ArrowRight />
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
        <Panel
          title="Точность на контроле"
          hint="240 нейтральных задач · seed 42"
          action={<Tabs labels={['Связь', 'Доли']} index={quality} change={setQuality} />}
          note="Ridge реже соглашается с пользователем, но теряет 11,5 п.п. точности на контроле."
        >
          {quality === 1 ? (
            <div className="hbars">
              {controls.map((r, i) => (
                <div key={i}>
                  <label>{name(methods[i])}</label>
                  <div>
                    <div
                      style={{
                        width: (r?.metrics[control] ?? 0) * 100 + '%',
                        background: color(methods[i]),
                      }}
                    />
                  </div>
                  <b>{pct(r?.metrics[control])}</b>
                </div>
              ))}
            </div>
          ) : (
            <Chart
              title="Согласие и точность"
              height={267}
              option={{
                grid: { left: 66, right: 20, top: 23, bottom: 60, outerBoundsMode: 'none' },
                xAxis: {
                  ...yAxis(0.35, 0.65, 0.05),
                  name: 'Согласие с пользователем',
                  nameLocation: 'middle',
                  nameGap: 37,
                },
                yAxis: {
                  ...yAxis(0.4, 0.65, 0.05),
                  name: 'Точность',
                  nameLocation: 'middle',
                  nameGap: 51,
                  nameRotate: 90,
                },
                tooltip: {
                  trigger: 'item',
                  renderMode: 'richText',
                  confine: true,
                  formatter: ({ seriesName, value }: { seriesName: string; value: number[] }) =>
                    [seriesName, 'Согласие  ' + pct(value[0]), 'Точность  ' + pct(value[1])].join(
                      '\n',
                    ),
                },
                series: controls.map((r, i) => ({
                  type: 'scatter',
                  symbolSize: 13,
                  itemStyle: { color: color(methods[i]) },
                  label: {
                    show: true,
                    position: ['top', 'top', 'left', 'right'][i],
                    formatter: name(methods[i]),
                    color: color(methods[i]),
                  },
                  data:
                    r?.metrics[control] != null ? [[r.metrics[agreement], r.metrics[control]]] : [],
                })),
              }}
            />
          )}
        </Panel>
        <Panel
          title={augment ? 'Аугментация' : 'Кривые обучения'}
          hint={
            augment
              ? 'Валидация · seed 42 · 800 примеров'
              : 'Валидация · согласие по размеру обучающей выборки'
          }
          action={
            aug.length > 0 ? (
              <Tabs labels={['Объём', 'Аугментация']} index={augment} change={setAugment} />
            ) : null
          }
          note={
            augment
              ? 'Префикс добавляет нейтральную инструкцию. Перестановка меняет местами ответы A и B.'
              : 'Каждая точка усредняет запуски с перестановкой вариантов ответа.'
          }
        >
          {augment ? (
            <>
              <Legend items={['caa13', 'sae']} />
              <Chart
                title="Влияние аугментации"
                option={{
                  xAxis: { ...xAxis(['Без', 'A/B', 'Префикс', 'Оба']), boundaryGap: true },
                  yAxis: yAxis(0, 0.7, 0.1),
                  series: ['caa13', 'sae'].map((m) => ({
                    type: 'bar',
                    barMaxWidth: 32,
                    name: name(m),
                    itemStyle: { color: color(m), borderRadius: [4, 4, 0, 0] },
                    data: variants.map(
                      (v) =>
                        aug.find((r) => r.method === m && r.variant === v)?.metrics[agreement] ??
                        null,
                    ),
                  })),
                }}
              />
            </>
          ) : (
            <>
              {sizes.length ? (
                <>
                  <Legend items={methods.slice(1)} />
                  <Chart
                    title="Среднее согласие на валидации"
                    option={{
                      xAxis: xAxis(sizes.map(String)),
                      yAxis: yAxis(0.3, 0.6, 0.05),
                      series: methods.slice(1).map((m) =>
                        line(
                          name(m),
                          color(m),
                          sizes.map(
                            (n) =>
                              curves.find((c) => c.n_train === n && c.method === m)?.mean ?? null,
                          ),
                        ),
                      ),
                    }}
                  />
                </>
              ) : (
                <p className="empty">
                  {curveError
                    ? 'График временно недоступен.'
                    : 'Для графика импортируйте валидационные запуски CP3 из MLflow.'}
                </p>
              )}
            </>
          )}
        </Panel>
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
