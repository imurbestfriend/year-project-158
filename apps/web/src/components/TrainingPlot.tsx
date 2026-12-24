import { useState } from 'react'
import { Chart, xAxis, yAxis, line } from './Chart'
import { Panel, Tabs, Legend } from './PlotPanel'
import type { Run, Curve } from '../api/lab'
import { methods, name, color, agreement, cp3, augmentationRuns } from '../lib/research'

export function TrainingPlot({
  runs,
  curves,
  curveError,
}: {
  runs: Run[]
  curves: Curve[]
  curveError: boolean
}) {
  const [augment, setAugment] = useState(0)
  const variants = cp3.variants
  const aug = augmentationRuns(runs)
  const sizes = [...new Set(curves.map((r) => r.n_train))].sort((a, b) => a - b)
  return (
    <Panel
      title={augment ? 'Аугментация' : 'Кривые обучения'}
      hint={
        augment
          ? 'Валидация · seed ' + cp3.seed + ' · ' + cp3.nTrain + ' примеров'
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
                    aug.find((r) => r.method === m && r.variant === v)?.metrics[agreement] ?? null,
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
                        (n) => curves.find((c) => c.n_train === n && c.method === m)?.mean ?? null,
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
  )
}
