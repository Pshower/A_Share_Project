import { useEffect, useRef } from 'react'
import * as echarts from 'echarts/core'
import { BarChart, CandlestickChart, LineChart } from 'echarts/charts'
import { DataZoomComponent, GridComponent, LegendComponent, TooltipComponent } from 'echarts/components'
import { CanvasRenderer } from 'echarts/renderers'

echarts.use([
  CandlestickChart,
  LineChart,
  BarChart,
  GridComponent,
  TooltipComponent,
  LegendComponent,
  DataZoomComponent,
  CanvasRenderer,
])

type Series = {
  dates: string[]
  open?: (number | null)[]
  high?: (number | null)[]
  low?: (number | null)[]
  close: (number | null)[]
  volume?: (number | null)[]
  ohlc: boolean
}

// Chinese market convention: red is up, green is down.
const UP = '#c23b45'
const DOWN = '#16815f'

export default function KChart({ data, height = 460 }: { data: Series; height?: number }) {
  const element = useRef<HTMLDivElement>(null)
  const instance = useRef<ReturnType<typeof echarts.init> | null>(null)

  useEffect(() => {
    if (!element.current) return
    const chart = echarts.init(element.current)
    instance.current = chart
    const observer = new ResizeObserver(() => chart.resize())
    observer.observe(element.current)
    return () => {
      observer.disconnect()
      chart.dispose()
      instance.current = null
    }
  }, [])

  useEffect(() => {
    const chart = instance.current
    if (!chart) return
    const hasVolume = Boolean(data.volume && data.volume.some((v) => v))
    const start = data.dates.length > 750 ? Math.round((1 - 750 / data.dates.length) * 100) : 0
    const price = data.ohlc
      ? {
          name: 'K 线',
          type: 'candlestick',
          data: data.dates.map((_, i) => [data.open![i], data.close[i], data.low![i], data.high![i]]),
          itemStyle: { color: UP, color0: DOWN, borderColor: UP, borderColor0: DOWN },
        }
      : {
          name: '收盘',
          type: 'line',
          data: data.close,
          showSymbol: false,
          lineStyle: { width: 1.6, color: '#3971c6' },
        }
    const series: any[] = [price]
    if (hasVolume) {
      series.push({
        name: '成交量',
        type: 'bar',
        xAxisIndex: 1,
        yAxisIndex: 1,
        data: data.volume!.map((v, i) => ({
          value: v,
          itemStyle: {
            color:
              data.ohlc && data.open![i] != null && data.close[i] != null && data.close[i]! < data.open![i]!
                ? DOWN
                : UP,
            opacity: 0.55,
          },
        })),
      })
    }
    chart.setOption(
      {
        animation: false,
        tooltip: { trigger: 'axis', axisPointer: { type: 'cross' }, confine: true },
        grid: hasVolume
          ? [
              { left: 64, right: 20, top: 16, height: '62%' },
              { left: 64, right: 20, top: '76%', height: '14%' },
            ]
          : [{ left: 64, right: 20, top: 16, bottom: 60 }],
        xAxis: [
          { type: 'category', data: data.dates, boundaryGap: true, axisLabel: { fontSize: 10, color: '#6d767c' } },
          ...(hasVolume
            ? [{ type: 'category', gridIndex: 1, data: data.dates, axisLabel: { show: false }, axisTick: { show: false } }]
            : []),
        ],
        yAxis: [
          { scale: true, splitLine: { lineStyle: { color: '#edf0f1' } }, axisLabel: { fontSize: 10, color: '#6d767c' } },
          ...(hasVolume
            ? [{ scale: true, gridIndex: 1, splitNumber: 2, axisLabel: { show: false }, splitLine: { show: false } }]
            : []),
        ],
        dataZoom: [
          { type: 'inside', xAxisIndex: hasVolume ? [0, 1] : [0], start, end: 100 },
          { type: 'slider', xAxisIndex: hasVolume ? [0, 1] : [0], start, end: 100, bottom: 8, height: 18 },
        ],
        series,
      },
      true,
    )
  }, [data])

  return <div className="chart" ref={element} style={{ height }} data-testid="kchart" />
}
