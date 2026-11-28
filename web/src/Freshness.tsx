import { useEffect, useState } from 'react'
import { TriangleAlert } from 'lucide-react'
import { api } from './api'

type Row = Record<string, any>

/** A red line when a daily product is behind the exchange calendar, with the next fixed run. */
export default function FreshnessBanner({ which }: { which: 'shadow' | 'paper' }) {
  const [data, setData] = useState<Row | null>(null)
  useEffect(() => {
    api<Row>('/freshness').then(setData).catch(() => setData(null))
  }, [which])
  const item = data?.items?.[which]
  if (!item) return null
  if (!item.stale)
    return (
      <p className="subtle-note fresh-note">
        {item.label}：数据截至 {item.last}（最新）。下次计划运行 {item.next_run || '—'}。
      </p>
    )
  return (
    <div className="callout warn" role="status">
      <TriangleAlert size={16} />
      <div>
        <strong>{item.label}不是最新的：</strong>数据停在 {item.last}，按交易日历应已到 {data!.expected_session}。
        下次计划运行 <b>{item.next_run || '—'}</b>（Windows 计划任务，休市日不运行）；该次运行会把中间缺的区间一并算进去。
      </div>
    </div>
  )
}
