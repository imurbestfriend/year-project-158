import { useEffect, useRef } from 'react'
import { init, use, type EChartsCoreOption } from 'echarts/core'
import { LineChart, BarChart, ScatterChart } from 'echarts/charts'
import { TooltipComponent, GridComponent, LegendComponent } from 'echarts/components'
import { SVGRenderer } from 'echarts/renderers'
import { pct } from '../lib/research'
use([
  LineChart,
  BarChart,
  ScatterChart,
  TooltipComponent,
  GridComponent,
  LegendComponent,
  SVGRenderer,
])
export const xAxis = (data: string[]) => ({
  type: 'category',
  data,
  boundaryGap: false,
  axisTick: { show: false },
  axisLine: { show: false },
  axisLabel: { margin: 12, hideOverlap: true, fontSize: 11 },
})
export const yAxis = (min = 0, max = 0.7, interval = 0.1) => ({
  type: 'value',
  min,
  max,
  interval,
  axisLabel: { formatter: (x: number) => Math.round(x * 100) + '%', margin: 10 },
  splitLine: { lineStyle: { color: 'rgba(144,151,171,.21)', type: 'dashed' } },
})
export function line(name: string, color: string, data: (number | null)[], dashed = false) {
  return {
    type: 'line',
    name,
    data,
    smooth: 0.18,
    symbol: 'circle',
    symbolSize: dashed ? 0 : 7,
    showSymbol: !dashed,
    itemStyle: { color, borderColor: 'white', borderWidth: 1.2 },
    lineStyle: { color, width: dashed ? 1.6 : 2.5, type: dashed ? 'dashed' : 'solid' },
  }
}
export function Chart({
  option,
  title,
  height = 226,
}: {
  option: EChartsCoreOption
  title: string
  height?: number
}) {
  const el = useRef<HTMLDivElement>(null)
  useEffect(() => {
    const node = el.current!
    const chart = init(node, undefined, { renderer: 'svg' })
    function draw() {
      const style = getComputedStyle(node)
      const v = (key: string) => style.getPropertyValue('--' + key).trim()
      chart.setOption(
        {
          animation: false,
          textStyle: { color: v('muted'), fontFamily: 'Inter Variable, sans-serif', fontSize: 11 },
          grid: { left: 42, right: 38, bottom: 34, top: 15, outerBoundsMode: 'none' },
          tooltip: {
            trigger: 'axis',
            confine: true,
            renderMode: 'richText',
            backgroundColor: v('panel'),
            borderColor: v('line'),
            textStyle: { color: v('text'), fontSize: 12 },
            valueFormatter: (val: number) => pct(val),
          },
          ...option,
          ...Object.fromEntries(
            ['xAxis', 'yAxis'].map((key) => {
              const axis = option[key] as { axisLabel?: object }
              return [
                key,
                {
                  ...axis,
                  nameTextStyle: { color: v('muted'), fontSize: 12 },
                  axisLabel: { ...axis.axisLabel, color: v('muted') },
                },
              ]
            }),
          ),
        },
        true,
      )
    }
    draw()
    const observer = new ResizeObserver(() => chart.resize())
    observer.observe(node)
    const theme = new MutationObserver(draw)
    theme.observe(document.documentElement, { attributes: true, attributeFilter: ['class'] })
    return () => {
      observer.disconnect()
      theme.disconnect()
      chart.dispose()
    }
  }, [option])
  return <div ref={el} role="img" aria-label={title} style={{ height, width: '100%' }} />
}
