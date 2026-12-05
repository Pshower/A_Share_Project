import { useEffect, useMemo, useRef, useState } from 'react'
import { ArrowLeft, Download, Play, RefreshCw, Search, Square } from 'lucide-react'
import { api, number } from './api'
import KChart from './KChart'

type Row = Record<string, any>
type Fail = (error: unknown) => void

export const TYPE_NAMES: Record<string, string> = {
  stock: 'A 股',
  etf: 'ETF',
  index: '指数',
  global: '海外与商品',
  bond: '债券指数',
  rate: '利率',
}
const SOURCE_NAMES: Record<string, string> = {
  snapshot: '下载快照',
  raw: '研究 CSV（2017–2024）',
  panel: '全市场收盘面板（仅收盘价）',
  etf_daily: 'ETF 日线（工作台下载）',
  etf_em: 'ETF 日线（东财 2024）',
  etf_close: 'ETF 收盘价（执行层缓存）',
  index_long: '指数长历史',
  index_daily: '指数日线（工作台下载）',
  global: '海外与商品',
  cbond: '中债全收益指数',
  treasury: '国债收益率曲线',
  shibor: 'SHIBOR',
}
const BASIS_NAMES: Record<string, string> = { unadjusted: '不复权', hfq: '后复权' }
const STATUS_NAMES: Record<string, string> = {
  queued: '排队中',
  running: '运行中',
  done: '完成',
  failed: '失败',
  stopped: '已停止',
  interrupted: '中断',
}
const DOWNLOADABLE = new Set(['stock', 'etf', 'index'])

function Heading({ eyebrow, title, text, onRefresh, busy }: Row) {
  return (
    <div className="page-heading">
      <div>
        <p className="eyebrow">{eyebrow}</p>
        <h1>{title}</h1>
        {text && <p>{text}</p>}
      </div>
      {onRefresh && (
        <button className="icon-button" aria-label="刷新" onClick={onRefresh} disabled={busy}>
          <RefreshCw size={18} className={busy ? 'spin' : ''} />
        </button>
      )}
    </div>
  )
}

export async function submitJob(kind: string, params: Row, fail: Fail) {
  try {
    const job = await api<Row>('/jobs', { method: 'POST', body: JSON.stringify({ kind, params }) })
    location.hash = `#data/jobs/${job.id}`
  } catch (error) {
    fail(error)
  }
}

/* ------------------------------------------------------------------ 标的目录 */
export function CatalogPage({ fail }: { fail: Fail }) {
  const [kind, setKind] = useState('stock')
  const [query, setQuery] = useState('')
  const [onlyData, setOnlyData] = useState<'all' | 'yes' | 'no'>('all')
  const [page, setPage] = useState(1)
  const [data, setData] = useState<Row | null>(null)
  const [busy, setBusy] = useState(false)

  async function load(nextPage = page) {
    setBusy(true)
    try {
      const params = new URLSearchParams({ type: kind, page: String(nextPage), size: '50' })
      if (query.trim()) params.set('q', query.trim())
      if (onlyData !== 'all') params.set('has_data', onlyData === 'yes' ? 'true' : 'false')
      setData(await api<Row>('/data/instruments?' + params.toString()))
      setPage(nextPage)
    } catch (error) {
      fail(error)
    } finally {
      setBusy(false)
    }
  }

  async function rebuild() {
    setBusy(true)
    try {
      await api('/data/catalog/refresh', { method: 'POST' })
      await load(1)
    } catch (error) {
      fail(error)
    } finally {
      setBusy(false)
    }
  }

  useEffect(() => {
    void load(1)
  }, [kind, onlyData])

  const counts = data?.counts || {}
  const pages = data ? Math.max(1, Math.ceil(data.total / data.size)) : 1

  return (
    <>
      <Heading
        eyebrow="数据展示"
        title="标的目录"
        text="仓库里所有可投资标的：数据在哪个文件、覆盖到哪天、是否有开高低收。没有数据的标的可以直接发起下载。"
        onRefresh={rebuild}
        busy={busy}
      />
      <section className="section">
        <div className="type-tabs">
          {Object.entries(TYPE_NAMES).map(([id, name]) => (
            <button key={id} className={kind === id ? 'primary' : ''} onClick={() => setKind(id)}>
              {name}
              <small>
                {number(counts[id]?.with_data)} / {number(counts[id]?.total)}
              </small>
            </button>
          ))}
        </div>
        <form
          className="toolbar-row"
          onSubmit={(event) => {
            event.preventDefault()
            void load(1)
          }}
        >
          <label className="search-box">
            <Search size={15} />
            <input value={query} onChange={(e) => setQuery(e.target.value)} placeholder="代码或名称" />
          </label>
          <select value={onlyData} onChange={(e) => setOnlyData(e.target.value as any)}>
            <option value="all">全部</option>
            <option value="yes">有数据</option>
            <option value="no">没有数据</option>
          </select>
          <button type="submit" disabled={busy}>
            查询
          </button>
          <span className="muted">
            共 {number(data?.total)} 个 · 目录生成于 {String(data?.built_at || '').slice(0, 19).replace('T', ' ')}
          </span>
        </form>
      </section>
      <section className="section">
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>代码</th>
                <th>名称</th>
                <th>起始</th>
                <th>最新</th>
                <th>行数</th>
                <th>口径</th>
                <th>标签</th>
                <th></th>
              </tr>
            </thead>
            <tbody>
              {(data?.rows || []).map((row: Row) => (
                <tr key={row.id}>
                  <td className="mono">
                    <a href={`#data/instrument/${row.type}/${row.code}`}>{row.code}</a>
                  </td>
                  <td>{row.name || '—'}</td>
                  <td>{row.first || '—'}</td>
                  <td>{row.last || '—'}</td>
                  <td>{number(row.rows)}</td>
                  <td>
                    {row.has_data
                      ? (row.ohlc ? '开高低收' : '仅收盘') +
                        (row.bases?.length ? ' · ' + row.bases.map((b: string) => BASIS_NAMES[b] || b).join('/') : '')
                      : '—'}
                  </td>
                  <td>
                    {(row.tags || []).map((tag: string) => (
                      <span className="badge" key={tag}>
                        {tag}
                      </span>
                    ))}
                  </td>
                  <td>
                    {!row.has_data && DOWNLOADABLE.has(row.type) ? (
                      <button className="text-button" onClick={() => downloadOne(row, fail)}>
                        <Download size={13} /> 下载
                      </button>
                    ) : (
                      <a href={`#data/instrument/${row.type}/${row.code}`}>查看</a>
                    )}
                  </td>
                </tr>
              ))}
              {data && data.rows.length === 0 && (
                <tr>
                  <td colSpan={8}>没有匹配的标的。</td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
        <div className="pager">
          <button disabled={busy || page <= 1} onClick={() => load(page - 1)}>
            上一页
          </button>
          <span>
            {page} / {pages}
          </span>
          <button disabled={busy || page >= pages} onClick={() => load(page + 1)}>
            下一页
          </button>
        </div>
      </section>
    </>
  )
}

function downloadOne(row: Row, fail: Fail) {
  const today = new Date().toISOString().slice(0, 10)
  if (row.type === 'stock') {
    if (row.has_data && row.last) {
      return submitJob(
        'update_stocks_incremental',
        { codes: [row.code], end: today, bases: ['unadjusted', 'hfq'] },
        fail,
      )
    }
    return submitJob(
      'download_stocks',
      { codes: [row.code], start: '2017-01-01', end: today, bases: ['unadjusted', 'hfq'] },
      fail,
    )
  }
  if (row.type === 'etf') return submitJob('download_etfs', { codes: [row.code] }, fail)
  if (row.type === 'index') return submitJob('download_indices', { codes: [row.code] }, fail)
}

/* ------------------------------------------------------------------ 标的详情 */
export function InstrumentPage({ kind, code, fail }: { kind: string; code: string; fail: Fail }) {
  const [info, setInfo] = useState<Row | null>(null)
  const [bars, setBars] = useState<Row | null>(null)
  const [basis, setBasis] = useState<string | null>(null)
  const [source, setSource] = useState<number | null>(null)
  const [message, setMessage] = useState('')
  const [busy, setBusy] = useState(false)

  useEffect(() => {
    api<Row>(`/data/instruments/${kind}/${code}`)
      .then((row) => {
        setInfo(row)
        if (row.bases?.includes('unadjusted')) setBasis('unadjusted')
        else if (row.bases?.length) setBasis(row.bases[0])
        else setBasis(null)
      })
      .catch(fail)
  }, [kind, code])

  useEffect(() => {
    if (!info) return
    if (!info.has_data) {
      setBars(null)
      setMessage('这个标的还没有数据。')
      return
    }
    setBusy(true)
    const params = new URLSearchParams()
    if (basis) params.set('basis', basis)
    if (source !== null) params.set('source', String(source))
    api<Row>(`/data/bars/${kind}/${code}?${params.toString()}`)
      .then((data) => {
        setBars(data)
        setMessage('')
      })
      .catch((error) => setMessage(String(error?.message || error)))
      .finally(() => setBusy(false))
  }, [info, basis, source])

  const last = bars ? bars.close.length - 1 : -1
  const change =
    bars && last > 0 && bars.close[last] != null && bars.close[last - 1]
      ? bars.close[last] / bars.close[last - 1] - 1
      : null

  return (
    <>
      <div className="page-heading">
        <div>
          <p className="eyebrow">
            <a href="#data/catalog" className="back-link">
              <ArrowLeft size={13} /> 标的目录
            </a>{' '}
            · {TYPE_NAMES[kind] || kind}
          </p>
          <h1>
            {info?.name || code} <span className="muted mono">{code}</span>
          </h1>
          <p>
            {info?.has_data
              ? `${info.first} → ${info.last} · ${number(info.rows)} 行`
              : '还没有数据'}
            {(info?.tags || []).map((tag: string) => (
              <span className="badge" key={tag}>
                {tag}
              </span>
            ))}
          </p>
        </div>
        {DOWNLOADABLE.has(kind) && info && (
          <button onClick={() => downloadOne(info, fail)}>
            <Download size={15} /> {info.has_data ? '更新数据' : '下载数据'}
          </button>
        )}
      </div>

      {bars && (
        <section className="section">
          <div className="stats-band">
            <div className="stat">
              <span>最新收盘</span>
              <strong>{number(bars.close[last], 3)}</strong>
              <small>{bars.dates[last]}</small>
            </div>
            <div className="stat">
              <span>日涨跌</span>
              <strong className={change == null ? '' : change > 0 ? 'positive' : change < 0 ? 'negative' : ''}>
                {change == null ? '—' : (change > 0 ? '+' : '') + (change * 100).toFixed(2) + '%'}
              </strong>
              <small>{kind === 'rate' ? '收益率的相对变化' : '相对前一交易日'}</small>
            </div>
            <div className="stat">
              <span>数据来源</span>
              <strong className="small-strong">{SOURCE_NAMES[bars.source.kind] || bars.source.kind}</strong>
              <small className="mono">{bars.source.path}</small>
            </div>
            <div className="stat">
              <span>口径</span>
              <strong className="small-strong">
                {bars.source.basis ? BASIS_NAMES[bars.source.basis] : bars.ohlc ? '原始价格' : '单序列'}
              </strong>
              <small>{bars.ohlc ? '开高低收 + 成交量' : '仅收盘 / 数值'}</small>
            </div>
          </div>
        </section>
      )}

      <section className="section">
        <div className="toolbar-row">
          {info && info.bases?.length > 1 && (
            <div className="button-group">
              {info.bases.map((b: string) => (
                <button
                  key={b}
                  className={basis === b ? 'primary' : ''}
                  onClick={() => {
                    setSource(null)
                    setBasis(b)
                  }}
                >
                  {BASIS_NAMES[b] || b}
                </button>
              ))}
            </div>
          )}
          {busy && <span className="muted">读取中…</span>}
          {message && <span className="muted">{message}</span>}
        </div>
        {bars && <KChart data={bars as any} />}
      </section>

      {bars?.quality && (
        <section className="section">
          <div className="section-heading">
            <h2>数据质量检查</h2>
            <span>复用 plan_backtest 简单拆分比例识别与本地交易日历</span>
          </div>
          <div className="stats-band">
            <div className="stat">
              <span>缺失交易日</span>
              <strong className={bars.quality.missing_sessions > 0 ? 'positive' : ''}>
                {bars.quality.checked_calendar ? number(bars.quality.missing_sessions) : '—'}
              </strong>
              <small>
                {bars.quality.checked_calendar
                  ? bars.quality.missing_sessions > 0
                    ? `示例：${(bars.quality.missing_sample || []).slice(0, 3).join('、')}`
                    : '区间内与交易日历一致'
                  : '非 A 股日历标的'}
              </small>
            </div>
            <div className="stat">
              <span>单日异常波动</span>
              <strong className={bars.quality.extreme_count > 0 ? 'positive' : ''}>
                {number(bars.quality.extreme_count)}
              </strong>
              <small>超过常规涨跌停阈值次数</small>
            </div>
            <div className="stat">
              <span>疑似拆分跳变</span>
              <strong className={(bars.quality.split_suspects || []).length > 0 ? 'positive' : ''}>
                {number((bars.quality.split_suspects || []).length)}
              </strong>
              <small>仅在不复权序列上检测（1/2, 1/3 等简单比）</small>
            </div>
            <div className="stat">
              <span>无效 OHLC / 零成交量</span>
              <strong>
                {number(bars.quality.invalid_ohlc)} / {number(bars.quality.zero_volume)}
              </strong>
              <small>高低倒挂或价格 ≤ 0 / 停牌零量</small>
            </div>
          </div>
          {((bars.quality.split_suspects || []).length > 0 || (bars.quality.extreme_moves || []).length > 0) && (
            <details className="subtle-note">
              <summary>展开异常明细（拆分疑点 / 单日大幅波动）</summary>
              <div className="table-wrap">
                <table>
                  <thead>
                    <tr>
                      <th>类别</th>
                      <th>日期</th>
                      <th>数值</th>
                    </tr>
                  </thead>
                  <tbody>
                    {(bars.quality.split_suspects || []).map((x: Row, i: number) => (
                      <tr key={`sp-${i}`}>
                        <td><span className="badge warn-badge">疑似拆分</span></td>
                        <td className="mono">{x.date}</td>
                        <td className="mono">价格比 {x.ratio}</td>
                      </tr>
                    ))}
                    {(bars.quality.extreme_moves || []).map((x: Row, i: number) => (
                      <tr key={`ex-${i}`}>
                        <td><span className="badge">异常波动</span></td>
                        <td className="mono">{x.date}</td>
                        <td className="mono">{(x.ret * 100).toFixed(2)}%</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </details>
          )}
        </section>
      )}

      {info && info.sources?.length > 0 && (
        <section className="section">
          <div className="section-heading">
            <h2>数据来源</h2>
            <span>同一标的可能有多份文件；图表默认读最新、最完整的一份</span>
          </div>
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>来源</th>
                  <th>口径</th>
                  <th>起始</th>
                  <th>最新</th>
                  <th>行数</th>
                  <th>文件</th>
                  <th></th>
                </tr>
              </thead>
              <tbody>
                {info.sources.map((s: Row, index: number) => (
                  <tr key={index} className={bars?.source?.path === s.path ? 'selected-row' : ''}>
                    <td>{SOURCE_NAMES[s.kind] || s.kind}</td>
                    <td>{s.basis ? BASIS_NAMES[s.basis] : s.ohlc ? '原始' : '—'}</td>
                    <td>{s.first}</td>
                    <td>{s.last}</td>
                    <td>{number(s.rows)}</td>
                    <td className="mono small">{s.path}</td>
                    <td>
                      <button className="text-button" onClick={() => setSource(index)}>
                        看这份
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}
    </>
  )
}

/* ------------------------------------------------------------------ 数据下载 */
export function DownloadPage({ fail }: { fail: Fail }) {
  const today = new Date().toISOString().slice(0, 10)
  const [kind, setKind] = useState('stock')
  const [codes, setCodes] = useState('')
  const [start, setStart] = useState('2017-01-01')
  const [end, setEnd] = useState(today)
  const [bases, setBases] = useState<string[]>(['unadjusted', 'hfq'])
  const [presets, setPresets] = useState<Row[]>([])

  useEffect(() => {
    api<Row[]>('/data/presets').then(setPresets).catch(fail)
  }, [])

  const parsed = useMemo(
    () => Array.from(new Set((codes.match(/\d{6}/g) || []).map((c) => c))),
    [codes],
  )

  function submit() {
    if (!parsed.length) return fail(new Error('请填写至少一个六位代码'))
    if (kind === 'stock') return submitJob('download_stocks', { codes: parsed, start, end, bases }, fail)
    if (kind === 'etf') return submitJob('download_etfs', { codes: parsed }, fail)
    return submitJob('download_indices', { codes: parsed }, fail)
  }

  return (
    <>
      <Heading
        eyebrow="数据展示"
        title="数据下载"
        text="下载在后台任务里一个一个跑（新浪接口，自带限速与重试），完成后标的目录自动更新。这里只写 data/，不会碰账本。"
      />
      <section className="section form-section">
        <div className="section-heading">
          <h2>下载什么</h2>
        </div>
        <div className="button-group">
          {(['stock', 'etf', 'index'] as const).map((id) => (
            <button key={id} className={kind === id ? 'primary' : ''} onClick={() => setKind(id)}>
              {TYPE_NAMES[id]}
            </button>
          ))}
        </div>
        <div className="preset-row">
          <span className="muted">快速填入：</span>
          {presets
            .filter((p) => p.type === kind)
            .map((p) => (
              <button key={p.id} className="text-button" onClick={() => setCodes(p.codes.join(' '))}>
                {p.name}（{p.codes.length}）
              </button>
            ))}
        </div>
        <label className="field">
          <span>代码（空格、逗号或换行分隔；已识别 {parsed.length} 个）</span>
          <textarea rows={5} value={codes} onChange={(e) => setCodes(e.target.value)} placeholder="例如 000001 600519 510300" />
        </label>
        {kind === 'stock' && (
          <div className="field-grid">
            <label className="field">
              <span>开始日期</span>
              <input type="date" value={start} onChange={(e) => setStart(e.target.value)} />
            </label>
            <label className="field">
              <span>结束日期</span>
              <input type="date" value={end} max={today} onChange={(e) => setEnd(e.target.value)} />
            </label>
            <div className="field">
              <span>价格口径</span>
              <div className="check-row">
                {['unadjusted', 'hfq'].map((b) => (
                  <label key={b}>
                    <input
                      type="checkbox"
                      checked={bases.includes(b)}
                      onChange={(e) =>
                        setBases(e.target.checked ? [...bases, b] : bases.filter((x) => x !== b))
                      }
                    />
                    {BASIS_NAMES[b]}
                  </label>
                ))}
              </div>
            </div>
          </div>
        )}
        {kind !== 'stock' && <p className="subtle-note">ETF 与指数下载全部可得历史（开高低收 + 成交量）。</p>}
        <div className="form-actions">
          {kind === 'stock' && (
            <button
              className="primary"
              onClick={() => {
                if (!parsed.length) return fail(new Error('请填写至少一个六位代码'))
                return submitJob('update_stocks_incremental', { codes: parsed, end, bases }, fail)
              }}
              disabled={!parsed.length || !bases.length}
              title="按目录中每只股票的最后日期 +1 天起补齐到结束日期，不重下全历史"
            >
              <Play size={15} /> 增量更新到 {end}
            </button>
          )}
          <button className={kind === 'stock' ? '' : 'primary'} onClick={submit} disabled={!parsed.length || (kind === 'stock' && !bases.length)}>
            <Play size={15} /> {kind === 'stock' ? '全区间下载' : '开始下载'}
          </button>
          <button
            onClick={() => submitJob('refresh_universe', {}, fail)}
            title="从新浪 / akshare 拉取最新的 A 股与 ETF 列表"
          >
            刷新标的列表
          </button>
        </div>
        {parsed.length > 300 && (
          <p className="subtle-note">
            {parsed.length} 个代码预计需要较长时间（股票每只约 6–10 秒 × 口径数）；可以随时在“任务”页停止，已完成的部分会保留。
          </p>
        )}
      </section>
    </>
  )
}

/* ------------------------------------------------------------------ 任务 */
export function JobsPage({ selected, fail }: { selected?: string; fail: Fail }) {
  const [jobs, setJobs] = useState<Row[]>([])
  const [detail, setDetail] = useState<Row | null>(null)
  const [log, setLog] = useState('')
  const offset = useRef(0)

  async function refresh() {
    try {
      setJobs(await api<Row[]>('/jobs'))
      if (selected) {
        setDetail(await api<Row>(`/jobs/${selected}`))
        const chunk = await api<Row>(`/jobs/${selected}/log?offset=${offset.current}`)
        if (chunk.text) {
          setLog((text) => text + chunk.text)
          offset.current = chunk.offset
        }
      }
    } catch (error) {
      fail(error)
    }
  }

  useEffect(() => {
    offset.current = 0
    setLog('')
    setDetail(null)
    void refresh()
    const timer = setInterval(refresh, 2000)
    return () => clearInterval(timer)
  }, [selected])

  const progress = detail?.progress
  return (
    <>
      <Heading eyebrow="数据展示" title="后台任务" text="一次只跑一个任务，其余排队；日志实时刷新。停止后已完成的部分会保留。" />
      <div className="master-detail">
        <section className="section">
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>任务</th>
                  <th>状态</th>
                  <th>提交时间</th>
                </tr>
              </thead>
              <tbody>
                {jobs.map((job) => (
                  <tr key={job.id} className={job.id === selected ? 'selected-row' : ''}>
                    <td>
                      <a href={`#data/jobs/${job.id}`}>{job.label}</a>
                    </td>
                    <td>
                      <span className={'status status-' + job.status}>{STATUS_NAMES[job.status] || job.status}</span>
                    </td>
                    <td>{String(job.created_at).slice(5, 19).replace('T', ' ')}</td>
                  </tr>
                ))}
                {jobs.length === 0 && (
                  <tr>
                    <td colSpan={3}>还没有任务。去“数据下载”发起一个。</td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
        </section>
        <section className="section">
          {detail ? (
            <>
              <div className="section-heading">
                <h2>{detail.label}</h2>
                <span>
                  {STATUS_NAMES[detail.status] || detail.status}
                  {progress?.total ? ` · ${number(progress.done)} / ${number(progress.total)}` : ''}
                </span>
              </div>
              {progress?.total ? (
                <div className="progress-track">
                  <div style={{ width: `${Math.min(100, (100 * progress.done) / progress.total)}%` }} />
                </div>
              ) : null}
              {detail.error && <p className="positive">{detail.error}</p>}
              <div className="toolbar-row">
                {(detail.status === 'running' || detail.status === 'queued') && (
                  <button onClick={() => api(`/jobs/${detail.id}/stop`, { method: 'POST' }).then(refresh).catch(fail)}>
                    <Square size={14} /> 停止
                  </button>
                )}
                {detail.result && <code className="small">{JSON.stringify(detail.result).slice(0, 240)}</code>}
              </div>
              <pre className="log-view">{log || '（暂无输出）'}</pre>
            </>
          ) : (
            <p className="empty">选择左侧的任务查看日志。</p>
          )}
        </section>
      </div>
    </>
  )
}

/* ------------------------------------------------------------------ 数据健康 */
export function HealthPage({ fail }: { fail: Fail }) {
  const [data, setData] = useState<Row | null>(null)
  const [datasets, setDatasets] = useState<Row[]>([])
  const [busy, setBusy] = useState(false)

  async function load() {
    setBusy(true)
    try {
      const [health, sets] = await Promise.all([api<Row>('/data/health'), api<Row[]>('/data/datasets')])
      setData(health)
      setDatasets(sets)
    } catch (error) {
      fail(error)
    } finally {
      setBusy(false)
    }
  }
  useEffect(() => {
    void load()
  }, [])

  const latest = data?.latest || {}
  const panel = data?.health?.panel || {}
  return (
    <>
      <Heading eyebrow="数据展示" title="数据健康" text="每类数据最新到哪天、交易日历还剩多久、原始档案有没有异常。" onRefresh={load} busy={busy} />
      <section className="section">
        <div className="stats-band">
          <div className="stat">
            <span>交易日历剩余</span>
            <strong className={data?.calendar_days_left != null && data.calendar_days_left < 45 ? 'positive' : ''}>
              {data?.calendar_days_left ?? '—'} 天
            </strong>
            <small>到期后每日任务会报错，需要更新日历</small>
          </div>
          <div className="stat">
            <span>前向面板</span>
            <strong className="small-strong">{panel.version || '—'}</strong>
            <small>
              缺失 {number(panel.missing_total)} · 跳变 {number(panel.jumps)}
            </small>
          </div>
          <div className="stat">
            <span>原始快照</span>
            <strong>{number(data?.health?.history?.snapshots)}</strong>
            <small>data/online/history</small>
          </div>
          <div className="stat">
            <span>目录生成</span>
            <strong className="small-strong">{String(data?.built_at || '').slice(0, 16).replace('T', ' ')}</strong>
            <small>数据变化后自动重建</small>
          </div>
        </div>
      </section>
      <section className="section">
        <div className="section-heading">
          <h2>各类标的最新日期</h2>
        </div>
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>类型</th>
                <th>有数据的标的</th>
                <th>最新日期</th>
              </tr>
            </thead>
            <tbody>
              {Object.entries(TYPE_NAMES).map(([id, name]) => (
                <tr key={id}>
                  <td>{name}</td>
                  <td>{number(latest[id]?.with_data)}</td>
                  <td>{latest[id]?.last || '—'}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
      <section className="section">
        <div className="section-heading">
          <h2>另类数据（特征来源）</h2>
          <span>右列是本仓当年的检验结论——“有数据”不等于“有用”</span>
        </div>
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>数据集</th>
                <th>文件</th>
                <th>大小</th>
                <th>最近更新</th>
                <th>检验结论</th>
              </tr>
            </thead>
            <tbody>
              {datasets.map((row) => (
                <tr key={row.id}>
                  <td>
                    {row.name} <span className="muted mono small">{row.id}</span>
                  </td>
                  <td>{number(row.files)}</td>
                  <td>{row.size_mb} MB</td>
                  <td>{row.modified || '—'}</td>
                  <td className="muted">{row.note}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </>
  )
}
