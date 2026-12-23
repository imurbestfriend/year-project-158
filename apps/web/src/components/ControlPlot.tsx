import { useState } from 'react'
import { Chart, yAxis } from './Chart'
import { Panel, Tabs } from './PlotPanel'
import { type Run } from '../api/lab'
import { methods, name, pct, color, control, agreement, cp3 } from '../lib/research'

export function ControlPlot({ controls }: { controls: (Run | undefined)[] }) {
  const [quality, setQuality] = useState(0)
  return (
    <Panel
      title="Точность на контроле"
      hint={'240 нейтральных задач · seed ' + cp3.seed}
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
                [seriesName, 'Согласие  ' + pct(value[0]), 'Точность  ' + pct(value[1])].join('\n'),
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
              data: r?.metrics[control] != null ? [[r.metrics[agreement], r.metrics[control]]] : [],
            })),
          }}
        />
      )}
    </Panel>
  )
}
