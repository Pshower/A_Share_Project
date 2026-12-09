import { useEffect, useMemo, useState } from 'react'
import { Copy, FileText, Play, RefreshCw, ShieldAlert, TriangleAlert, Unlock } from 'lucide-react'
import { api, number, percent } from './api'
import Chart from './Chart'

type Row = Record<string, any>
type Fail = (error: unknown) => void

const KIND_NAMES: Record<string, string> = { allocation: '资产配置', selection: '选股' }
const JOB_NAMES: Record<string, string> = { daily: '每日链（21:30）', e1: '股票影子（20:00）', backup: '备份（22:00）' }

function signed(value: unknown, digits = 2) {
  if (typeof value !== 'number' || !Number.isFinite(value)) return '—'
  return (value > 0 ? '+' : '') + percent(value, digits)
}

function tone(value: unknown) {
  return typeof value === 'number' && Number.isFinite(value)
    ? value > 0
      ? 'positive'
      : value < 0
        ? 'negative'
        : ''
    : ''
}

function SampleBadge({ sample }: { sample?: Row }) {
  if (!sample) return <span className="badge">—</span>
  return (
    <span className={'badge ' + (sample.is_oos ? 'succeeded' : 'sample-in')} title="只有纯前向段标样本外">
      {sample.label} · {sample.oos_badge}
    </span>
  )
}

/* ============================================================================
 * 1. 回测登记与并排比较 (#compare/runs)
 * ============================================================================ */
export function CompareRunsPage({ fail }: { fail: Fail }) {
  const [runs, setRuns] = useState<Row[]>([])
  const [kindFilter, setKindFilter] = useState<'all' | 'allocation' | 'selection'>('all')
  const [selected, setSelected] = useState<string[]>([])
  const [benchmarkId, setBenchmarkId] = useState<string>('')
  const [randomId, setRandomId] = useState<string>('')
  const [withBreakeven, setWithBreakeven] = useState<boolean>(false)
  const [logScale, setLogScale] = useState<boolean>(false)
  const [result, setResult] = useState<Row | null>(null)
  const [busy, setBusy] = useState(false)

  async function loadRuns() {
    try {
      const list = await api<Row[]>('/backtests')
      setRuns(list)
    } catch (error) {
      fail(error)
    }
  }

  useEffect(() => {
    void loadRuns()
  }, [])

  const visibleRuns = useMemo(
    () => (kindFilter === 'all' ? runs : runs.filter((r) => r.kind === kindFilter)),
    [runs, kindFilter],
  )

  function toggle(runId: string) {
    setSelected((prev) => {
      if (prev.includes(runId)) return prev.filter((id) => id !== runId)
      if (prev.length >= 6) return prev
      return [...prev, runId]
    })
  }

  function quickPickAllocation() {
    const targetPresets = ['cppi_four_legs', 'fixed_6040', 'equal_four', 'min_variance', 'min_cvar', 'hs300_hold']
    const picked: string[] = []
    let bench = ''
    for (const p of targetPresets) {
      const found = runs.find((r) => r.preset === p)
      if (found && picked.length < 6) {
        picked.push(found.run_id)
        if (p === 'hs300_hold') bench = found.run_id
      }
    }
    setKindFilter('all')
    setSelected(picked)
    setBenchmarkId(bench || picked[picked.length - 1] || '')
    setRandomId('')
  }

  function quickPickSelection() {
    const e1 = runs.find((r) => r.preset === 'e1_reversal_top30')
    const pool = runs.find((r) => r.preset === 'pool_equal')
    const rnd = runs.find((r) => r.preset === 'random_30')
    const picked = [e1, pool, rnd].filter(Boolean).map((r) => r!.run_id)
    setKindFilter('all')
    setSelected(picked)
    setBenchmarkId(pool?.run_id || '')
    setRandomId(rnd?.run_id || '')
  }

  async function runCompare(ids = selected, bench = benchmarkId, rnd = randomId, be = withBreakeven) {
    if (ids.length === 0) return
    setBusy(true)
    try {
      const data = await api<Row>('/compare', {
        method: 'POST',
        body: JSON.stringify({
          run_ids: ids,
          benchmark_id: bench || null,
          random_id: rnd || null,
          with_breakeven: be,
        }),
      })
      setResult(data)
    } catch (error) {
      fail(error)
    } finally {
      setBusy(false)
    }
  }

  // Auto-run comparison when user selects 2+ runs (without breakeven unless toggled)
  useEffect(() => {
    if (selected.length >= 2) {
      void runCompare(selected, benchmarkId, randomId, withBreakeven)
    } else if (selected.length === 0) {
      setResult(null)
    }
  }, [selected, benchmarkId, randomId, withBreakeven])

  const hasSelectionInPick = selected.some((id) => runs.find((r) => r.run_id === id)?.kind === 'selection')
  const randomCandidates = runs.filter((r) => r.signal_type === 'random')

  return (
    <>
      <div className="page-heading">
        <div>
          <p className="eyebrow">策略比较</p>
          <h1>回测登记与并排比较</h1>
          <p>
            勾选 2–6 次回测并排比较：同口径指标、叠加曲线、回撤、滚动 12 个月收益、年度收益、盈亏平衡成本与多起点分布。
          </p>
        </div>
        <button className="icon-button" aria-label="刷新" onClick={loadRuns}>
          <RefreshCw size={18} />
        </button>
      </div>

      <section className="section">
        <div className="section-heading">
          <h2>回测登记（{visibleRuns.length} / {runs.length}）</h2>
          <span>勾选 2–6 条即可并排对比</span>
        </div>
        <div className="toolbar-row">
          <div className="button-group">
            {(
              [
                ['all', '全部'],
                ['allocation', '资产配置'],
                ['selection', '选股'],
              ] as const
            ).map(([k, label]) => (
              <button key={k} className={kindFilter === k ? 'primary' : ''} onClick={() => setKindFilter(k)}>
                {label}
              </button>
            ))}
          </div>
          <button onClick={quickPickAllocation}>一键选：配置预设族</button>
          <button onClick={quickPickSelection}>一键选：选股三对照（E1 + 同池 + 随机）</button>
          {selected.length > 0 && (
            <button onClick={() => { setSelected([]); setResult(null) }}>清空已选（{selected.length}）</button>
          )}
        </div>

        <div className="table-wrap" style={{ maxHeight: 340 }}>
          <table>
            <thead>
              <tr>
                <th style={{ width: 32 }}>选</th>
                <th>策略</th>
                <th>类型</th>
                <th>区间（数据截止）</th>
                <th>精度 / 成本</th>
                <th>样本窗</th>
                <th>年化</th>
                <th>最大回撤</th>
                <th>多起点</th>
                <th>稳健性</th>
              </tr>
            </thead>
            <tbody>
              {visibleRuns.map((r) => {
                const m = r.metrics || {}
                const s = r.sweep?.summary
                const checked = selected.includes(r.run_id)
                return (
                  <tr
                    key={r.run_id}
                    className={checked ? 'selected-row' : ''}
                    onClick={() => toggle(r.run_id)}
                    style={{ cursor: 'pointer' }}
                  >
                    <td onClick={(e) => e.stopPropagation()}>
                      <input
                        type="checkbox"
                        checked={checked}
                        disabled={!checked && selected.length >= 6}
                        onChange={() => toggle(r.run_id)}
                      />
                    </td>
                    <td>
                      <strong>{r.name}</strong>
                      <small className="subtext mono">{String(r.spec_hash || '').slice(0, 10)} · {r.run_id}</small>
                    </td>
                    <td>{KIND_NAMES[r.kind] || r.kind}</td>
                    <td>
                      {r.start} → {r.end}
                      <small className="subtext">截止 {r.data_last || '—'}</small>
                    </td>
                    <td>
                      {r.fidelity === 'weight' ? '权重级' : '股数级'}
                      <small className="subtext">{r.cost_text || '—'}</small>
                    </td>
                    <td>
                      <SampleBadge sample={r.sample} />
                    </td>
                    <td className={tone(m.cagr)}>{signed(m.cagr)}</td>
                    <td>{percent(m.max_drawdown)}</td>
                    <td>{s ? `${s.runs} 个 · 中位 ${percent(s.cagr_median)}` : '—'}</td>
                    <td onClick={(e) => e.stopPropagation()}>
                      <a href={`#compare/robustness/${r.run_id}`} className="row-link">
                        {r.has_robustness ? '查看检验' : '去检验'}
                      </a>
                    </td>
                  </tr>
                )
              })}
              {visibleRuns.length === 0 && (
                <tr>
                  <td colSpan={10}>还没有回测记录：先到“投资策略”页面提交回测。</td>
                </tr>
              )}
            </tbody>
          </table>
        </div>

        <div className="toolbar-row" style={{ marginTop: 14 }}>
          <label className="field inline">
            <span>超额基准</span>
            <select value={benchmarkId} onChange={(e) => setBenchmarkId(e.target.value)} style={{ width: 240 }}>
              <option value="">不设基准（超额显示 —）</option>
              {runs.map((r) => (
                <option key={r.run_id} value={r.run_id}>
                  {r.name}（{r.start}→{r.end}）
                </option>
              ))}
            </select>
          </label>
          {hasSelectionInPick && (
            <label className="field inline">
              <span>随机对照</span>
              <select value={randomId} onChange={(e) => setRandomId(e.target.value)} style={{ width: 220 }}>
                <option value="">自动识别已选中的随机策略</option>
                {randomCandidates.map((r) => (
                  <option key={r.run_id} value={r.run_id}>
                    {r.name}（{r.start}→{r.end}）
                  </option>
                ))}
              </select>
            </label>
          )}
          <label className="check-row" style={{ minHeight: 0 }}>
            <input type="checkbox" checked={withBreakeven} onChange={(e) => setWithBreakeven(e.target.checked)} />
            <span>实时计算盈亏平衡成本</span>
          </label>
          <button
            className="primary"
            onClick={() => runCompare()}
            disabled={selected.length === 0 || busy}
          >
            <Play size={14} /> {busy ? '计算中…' : `并排比较（${selected.length}）`}
          </button>
        </div>
      </section>

      {result && (
        <>
          <div className="callout">
            <ShieldAlert size={16} />
            <div>
              <strong>试验账本与诚实性约束：</strong>
              本次比较涉及策略已记录 <b>{result.trials?.matched_total ?? 0}</b> 次试验（工作台自动记录共{' '}
              <b>{result.trials?.workbench_total ?? 0}</b> 次，试验账本总计 <b>{result.trials?.ledger_total ?? 0}</b> 条）。
              只有纯前向段标“样本外”，其余一律标“样本内”；选股策略缺少同池等权基准或随机对照时超额一律显示“—”；成本最低按法定费率计。
              {result.common_range ? (
                <> 公共重叠区间：<b>{result.common_range[0]} → {result.common_range[1]}</b>（{result.common_days} 个交易日）。</>
              ) : (
                <> 所选回测时间区间无公共重叠，图表按各自起点归一化后按日期并集展示。</>
              )}
            </div>
          </div>

          {Object.keys(result.contaminated_families || {}).length > 0 && (
            <div className="callout warn">
              <TriangleAlert size={16} />
              <div>
                <strong>已消耗留出段的研究族提示：</strong>
                {Object.entries(result.contaminated_families).map(([fam, text]) => (
                  <div key={fam}>
                    <span className="mono">{fam}</span>：{String(text)}
                  </div>
                ))}
              </div>
            </div>
          )}

          <section className="section">
            <div className="section-heading">
              <h2>并排指标表</h2>
              <span>
                {result.benchmark_name ? `基准：${result.benchmark_name}` : '未选基准'}
                {result.random_name ? ` · 随机对照：${result.random_name}` : ''}
              </span>
            </div>
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>策略</th>
                    <th>样本窗</th>
                    <th>精度 / 口径</th>
                    <th>年化</th>
                    <th>波动</th>
                    <th>Sharpe</th>
                    <th>最大回撤</th>
                    <th>恢复天数</th>
                    <th>年换手</th>
                    <th>年成本</th>
                    <th>超额（NW t）</th>
                    <th>盈亏平衡成本</th>
                  </tr>
                </thead>
                <tbody>
                  {(result.rows || []).map((r: Row) => {
                    const m = r.metrics || {}
                    return (
                      <tr key={r.run_id}>
                        <td>
                          <strong>{r.name}</strong>
                          <small className="subtext">{r.start} → {r.end}</small>
                        </td>
                        <td>
                          <SampleBadge sample={r.sample} />
                        </td>
                        <td>
                          {r.fidelity === 'weight' ? '权重级' : '股数级'} · {r.convention}
                        </td>
                        <td className={tone(m.cagr)}>{signed(m.cagr)}</td>
                        <td>{percent(m.vol)}</td>
                        <td>{m.sharpe == null ? '—' : number(m.sharpe, 2)}</td>
                        <td>{percent(m.max_drawdown)}</td>
                        <td>{m.recovery_days == null ? '—' : `${m.recovery_days} 日`}</td>
                        <td>{m.turnover_per_year == null ? '—' : `${number(m.turnover_per_year, 1)}×`}</td>
                        <td>{m.costless ? '无成本参照' : percent(m.cost_per_year)}</td>
                        <td title={r.excess_reason || ''}>
                          {r.excess == null ? (
                            <span className="muted">—{r.excess_reason ? `（${r.excess_reason}）` : ''}</span>
                          ) : (
                            <span className={tone(r.excess)}>
                              {signed(r.excess)}
                              {r.excess_t != null ? ` (t=${number(r.excess_t, 2)})` : ''}
                            </span>
                          )}
                        </td>
                        <td>
                          {r.breakeven ? (
                            r.breakeven.label
                          ) : (
                            <a href={`#compare/robustness/${r.run_id}`} className="row-link">
                              {r.excess != null ? '勾选上方或去稳健性' : '—'}
                            </a>
                          )}
                        </td>
                      </tr>
                    )
                  })}
                </tbody>
              </table>
            </div>
          </section>

          <section className="section">
            <div className="section-heading">
              <h2>净值与回撤叠加</h2>
              <label className="check-row" style={{ minHeight: 0 }}>
                <input type="checkbox" checked={logScale} onChange={(e) => setLogScale(e.target.checked)} />
                <span>净值用对数坐标</span>
              </label>
            </div>
            <div className="two-charts">
              <div>
                <h3 className="chart-title">
                  归一化净值（{result.aligned_mode === 'common' ? '公共起点 = 1.0' : '各自起点 = 1.0'}）
                </h3>
                <Chart
                  x={result.charts?.dates || []}
                  series={result.charts?.nav || []}
                  log={logScale}
                  height={280}
                />
              </div>
              <div>
                <h3 className="chart-title">回撤叠加</h3>
                <Chart
                  x={result.charts?.dates || []}
                  series={result.charts?.drawdown || []}
                  percentage
                  height={280}
                />
              </div>
            </div>
          </section>

          <section className="section">
            <div className="section-heading">
              <h2>滚动 12 个月收益与年度收益</h2>
              <span>滚动窗 = 242 个交易日</span>
            </div>
            <div className="two-charts">
              <div>
                <h3 className="chart-title">滚动 12 个月收益</h3>
                {(result.charts?.rolling_12m?.dates || []).length > 0 ? (
                  <Chart
                    x={result.charts.rolling_12m.dates}
                    series={result.charts.rolling_12m.series}
                    percentage
                    height={260}
                  />
                ) : (
                  <p className="empty">重叠区间不足 242 个交易日，无法计算滚动 12 个月收益。</p>
                )}
              </div>
              <div>
                <h3 className="chart-title">年度收益对比</h3>
                <Chart
                  x={result.charts?.annual?.years || []}
                  series={result.charts?.annual?.series || []}
                  percentage
                  kind="bar"
                  height={260}
                />
              </div>
            </div>

            {(result.charts?.annual?.years || []).length > 0 && (
              <div className="table-wrap" style={{ marginTop: 14 }}>
                <table>
                  <thead>
                    <tr>
                      <th>策略</th>
                      {result.charts.annual.years.map((yr: string) => (
                        <th key={yr}>{yr}</th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {result.charts.annual.series.map((s: Row) => (
                      <tr key={s.run_id}>
                        <td><strong>{s.name}</strong></td>
                        {s.values.map((v: number | null, i: number) => (
                          <td key={i} className={tone(v)}>
                            {v == null ? '—' : signed(v, 1)}
                          </td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </section>

          {(result.multi_start || []).length > 0 && (
            <section className="section">
              <div className="section-heading">
                <h2>多起点分布与按利率档分组</h2>
                <span>月度起点扫描结果（不因单一起点运气失真）</span>
              </div>
              <div className="table-wrap">
                <table>
                  <thead>
                    <tr>
                      <th>策略</th>
                      <th>起点数</th>
                      <th>年化最低</th>
                      <th>年化 P25</th>
                      <th>年化中位</th>
                      <th>年化 P75</th>
                      <th>年化最高</th>
                      <th>最差回撤</th>
                      <th>回撤中位</th>
                      <th>守住 −10% 占比</th>
                      <th>≥ 7% 占比</th>
                    </tr>
                  </thead>
                  <tbody>
                    {result.multi_start.map((ms: Row) => {
                      const q = ms.quantiles || {}
                      const sm = ms.summary || {}
                      return (
                        <tr key={ms.run_id}>
                          <td><strong>{ms.name}</strong></td>
                          <td>{q.runs}</td>
                          <td className={tone(q.cagr?.min)}>{signed(q.cagr?.min)}</td>
                          <td className={tone(q.cagr?.q25)}>{signed(q.cagr?.q25)}</td>
                          <td className={tone(q.cagr?.median)}><strong>{signed(q.cagr?.median)}</strong></td>
                          <td className={tone(q.cagr?.q75)}>{signed(q.cagr?.q75)}</td>
                          <td className={tone(q.cagr?.max)}>{signed(q.cagr?.max)}</td>
                          <td>{percent(q.drawdown?.worst)}</td>
                          <td>{percent(q.drawdown?.median)}</td>
                          <td>{percent(sm.share_under_cap, 1)}</td>
                          <td>{percent(sm.share_over_target, 1)}</td>
                        </tr>
                      )
                    })}
                  </tbody>
                </table>
              </div>

              {result.multi_start.some((ms: Row) => (ms.yield_buckets || []).length > 0) && (
                <>
                  <h3 className="chart-title" style={{ marginTop: 18 }}>
                    按起点 10 年期国债收益率分档（同 daily_ops 口径）
                  </h3>
                  <div className="table-wrap">
                    <table>
                      <thead>
                        <tr>
                          <th>策略</th>
                          <th>利率档</th>
                          <th>起点数</th>
                          <th>年化中位</th>
                          <th>年化区间</th>
                          <th>回撤中位</th>
                          <th>最差回撤</th>
                        </tr>
                      </thead>
                      <tbody>
                        {result.multi_start.flatMap((ms: Row) =>
                          (ms.yield_buckets || []).map((b: Row) => (
                            <tr key={`${ms.run_id}-${b.bucket}`}>
                              <td><strong>{ms.name}</strong></td>
                              <td>{b.bucket}</td>
                              <td>{b.runs}</td>
                              <td className={tone(b.cagr_median)}>{signed(b.cagr_median)}</td>
                              <td>{signed(b.cagr_min, 1)} ~ {signed(b.cagr_max, 1)}</td>
                              <td>{percent(b.drawdown_median)}</td>
                              <td>{percent(b.drawdown_worst)}</td>
                            </tr>
                          )),
                        )}
                      </tbody>
                    </table>
                  </div>
                </>
              )}
            </section>
          )}
        </>
      )}
    </>
  )
}

/* ============================================================================
 * 2. 稳健性检验 (#compare/robustness/<run_id>)
 * ============================================================================ */
export function RobustnessPage({ selected, fail }: { selected?: string; fail: Fail }) {
  const [runs, setRuns] = useState<Row[]>([])
  const [runId, setRunId] = useState<string>(selected || '')
  const [benchmarkId, setBenchmarkId] = useState<string>('')
  const [data, setData] = useState<Row | null>(null)
  const [busy, setBusy] = useState(false)

  useEffect(() => {
    api<Row[]>('/backtests')
      .then((list) => {
        setRuns(list)
        if (!runId && list.length > 0) setRunId(list[0].run_id)
      })
      .catch(fail)
  }, [])

  useEffect(() => {
    if (selected) setRunId(selected)
  }, [selected])

  useEffect(() => {
    if (!runId) return
    api<Row>(`/backtests/${runId}/robustness`)
      .then((res) => {
        if (res.ready) {
          setData(res)
          if (res.benchmark_id && !benchmarkId) setBenchmarkId(res.benchmark_id)
        } else {
          setData(null)
        }
      })
      .catch(fail)
  }, [runId])

  async function runCheck() {
    if (!runId) return
    setBusy(true)
    try {
      const res = await api<Row>(`/backtests/${runId}/robustness`, {
        method: 'POST',
        body: JSON.stringify({ benchmark_id: benchmarkId || null }),
      })
      setData(res)
    } catch (error) {
      fail(error)
    } finally {
      setBusy(false)
    }
  }

  const drop = data?.drop_best_year || {}
  const be = data?.breakeven || null

  return (
    <>
      <div className="page-heading">
        <div>
          <p className="eyebrow">策略比较</p>
          <h1>稳健性检验</h1>
          <p>对任意一次回测做三项压力测试：成本 0.5× / 1× / 2×（及盈亏平衡成本）、起点平移 ±1 个月、去掉最好的一年。</p>
        </div>
      </div>

      <section className="section">
        <div className="toolbar-row">
          <label className="field inline">
            <span>待检回测</span>
            <select value={runId} onChange={(e) => setRunId(e.target.value)} style={{ width: 320 }}>
              {runs.map((r) => (
                <option key={r.run_id} value={r.run_id}>
                  {r.name}（{r.start}→{r.end}）
                </option>
              ))}
            </select>
          </label>
          <label className="field inline">
            <span>基准（用于超额与盈亏平衡）</span>
            <select value={benchmarkId} onChange={(e) => setBenchmarkId(e.target.value)} style={{ width: 260 }}>
              <option value="">不设基准</option>
              {runs
                .filter((r) => r.run_id !== runId)
                .map((r) => (
                  <option key={r.run_id} value={r.run_id}>
                    {r.name}（{r.start}→{r.end}）
                  </option>
                ))}
            </select>
          </label>
          <button className="primary" onClick={runCheck} disabled={!runId || busy}>
            <Play size={14} /> {busy ? '检验中…' : '运行稳健性检验'}
          </button>
        </div>
      </section>

      {!data ? (
        <section className="section">
          <p className="empty">选择回测和基准后点击“运行稳健性检验”，结果会自动缓存。</p>
        </section>
      ) : (
        <>
          <div className="stats-band">
            <div className="stat">
              <span>检验对象</span>
              <strong className="small-strong">{data.name}</strong>
              <small>
                {data.start} → {data.end} · <SampleBadge sample={data.sample} />
              </small>
            </div>
            <div className="stat">
              <span>基准年化（1× 成本）</span>
              <strong className={tone(data.base_metrics?.cagr)}>{signed(data.base_metrics?.cagr)}</strong>
              <small>最大回撤 {percent(data.base_metrics?.max_drawdown)}</small>
            </div>
            <div className="stat">
              <span>盈亏平衡成本</span>
              <strong className="small-strong">{be ? be.label : '未选基准'}</strong>
              <small>{data.benchmark_name ? `相对 ${data.benchmark_name}` : '选基准后可计算'}</small>
            </div>
            <div className="stat">
              <span>去掉最好一年后年化</span>
              <strong className={tone(drop.cagr)}>
                {drop.status === 'ready' ? signed(drop.cagr) : '—'}
              </strong>
              <small>
                {drop.status === 'ready'
                  ? `去掉 ${drop.best_year} 年（${signed(drop.best_year_return, 1)}）`
                  : '年份不足'}
              </small>
            </div>
          </div>

          <section className="section">
            <div className="section-heading">
              <h2>一、成本敏感性（0.5× / 1× / 2×）与盈亏平衡成本</h2>
              <span>0.5× 仅供敏感性参考，实际交易不可低于法定最低费率</span>
            </div>
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>成本倍数</th>
                    <th>年化</th>
                    <th>Sharpe</th>
                    <th>最大回撤</th>
                    <th>年成本拖累</th>
                    <th>相对基准超额（NW t）</th>
                    <th>说明</th>
                  </tr>
                </thead>
                <tbody>
                  {(data.cost_sensitivity || []).map((row: Row) => (
                    <tr key={row.label} className={row.multiplier === 1 ? 'selected-row' : ''}>
                      <td><strong>{row.label}</strong></td>
                      <td className={tone(row.metrics?.cagr)}>{signed(row.metrics?.cagr)}</td>
                      <td>{row.metrics?.sharpe == null ? '—' : number(row.metrics.sharpe, 2)}</td>
                      <td>{percent(row.metrics?.max_drawdown)}</td>
                      <td>{percent(row.metrics?.cost_per_year)}</td>
                      <td className={tone(row.excess)}>
                        {row.excess == null
                          ? '—'
                          : `${signed(row.excess)}${row.excess_t != null ? ` (t=${number(row.excess_t, 2)})` : ''}`}
                      </td>
                      <td className="muted">{row.note}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            {be && (be.points || []).length > 0 && (
              <div style={{ marginTop: 16 }}>
                <h3 className="chart-title">
                  超额随成本倍数变化（盈亏平衡：{be.label}）
                </h3>
                <Chart
                  x={be.points.map((p: Row) => `${p.multiplier}×`)}
                  series={[{ name: '年化超额', values: be.points.map((p: Row) => p.excess) }]}
                  percentage
                  height={220}
                />
              </div>
            )}
          </section>

          <section className="section">
            <div className="section-heading">
              <h2>二、起点前后平移（±1 个月 / ±21 交易日）</h2>
              <span>检验结论是否依赖碰巧选中的入场日</span>
            </div>
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>档位</th>
                    <th>实际区间</th>
                    <th>交易日</th>
                    <th>年化</th>
                    <th>Sharpe</th>
                    <th>最大回撤</th>
                    <th>终值</th>
                  </tr>
                </thead>
                <tbody>
                  {(data.start_shift || []).map((row: Row) => (
                    <tr key={row.label} className={row.shift === 0 ? 'selected-row' : ''}>
                      <td><strong>{row.label}</strong></td>
                      {row.status === 'ready' ? (
                        <>
                          <td>{row.start} → {row.end}</td>
                          <td>{row.metrics?.days}</td>
                          <td className={tone(row.metrics?.cagr)}>{signed(row.metrics?.cagr)}</td>
                          <td>{row.metrics?.sharpe == null ? '—' : number(row.metrics.sharpe, 2)}</td>
                          <td>{percent(row.metrics?.max_drawdown)}</td>
                          <td>{number(row.metrics?.final, 0)}</td>
                        </>
                      ) : (
                        <td colSpan={6} className="muted">超出数据范围或剩余不足 30 个交易日</td>
                      )}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>

          <section className="section">
            <div className="section-heading">
              <h2>三、去掉最好的一年</h2>
              <span>检验收益是否完全由某一次大行情撑起</span>
            </div>
            {drop.status === 'ready' ? (
              <div className="two-charts">
                <div className="table-wrap">
                  <table>
                    <tbody>
                      <tr>
                        <th>被去掉的最好年份</th>
                        <td>
                          <strong>{drop.best_year} 年</strong>（当年收益{' '}
                          <span className={tone(drop.best_year_return)}>{signed(drop.best_year_return)}</span>）
                        </td>
                      </tr>
                      <tr>
                        <th>剩余年化</th>
                        <td className={tone(drop.cagr)}>
                          <strong>{signed(drop.cagr)}</strong>（原 {signed(data.base_metrics?.cagr)}）
                        </td>
                      </tr>
                      <tr>
                        <th>剩余 Sharpe</th>
                        <td>
                          {drop.sharpe == null ? '—' : number(drop.sharpe, 2)}（原{' '}
                          {data.base_metrics?.sharpe == null ? '—' : number(data.base_metrics.sharpe, 2)}）
                        </td>
                      </tr>
                      <tr>
                        <th>剩余最大回撤</th>
                        <td>{percent(drop.max_drawdown)}（原 {percent(data.base_metrics?.max_drawdown)}）</td>
                      </tr>
                      <tr>
                        <th>剩余累计收益</th>
                        <td className={tone(drop.total_return)}>{signed(drop.total_return)}</td>
                      </tr>
                    </tbody>
                  </table>
                </div>
                <div>
                  <h3 className="chart-title">各自然年收益（最突出一年已剔除重算）</h3>
                  <Chart
                    x={Object.keys(drop.annual || {})}
                    series={[{ name: '年度收益', values: Object.values(drop.annual || {}) as number[] }]}
                    percentage
                    kind="bar"
                    height={220}
                  />
                </div>
              </div>
            ) : (
              <p className="subtle-note">回测跨度不足两年，无法做“去掉最好的一年”检验。</p>
            )}
          </section>

          {(data.yield_buckets || []).length > 0 && (
            <section className="section">
              <div className="section-heading">
                <h2>四、按起点 10 年期国债收益率分档</h2>
                <span>来自该回测的多起点扫描</span>
              </div>
              <div className="table-wrap">
                <table>
                  <thead>
                    <tr>
                      <th>利率档</th>
                      <th>起点数</th>
                      <th>年化中位</th>
                      <th>年化区间</th>
                      <th>回撤中位</th>
                      <th>最差回撤</th>
                    </tr>
                  </thead>
                  <tbody>
                    {data.yield_buckets.map((b: Row) => (
                      <tr key={b.bucket}>
                        <td><strong>{b.bucket}</strong></td>
                        <td>{b.runs}</td>
                        <td className={tone(b.cagr_median)}>{signed(b.cagr_median)}</td>
                        <td>{signed(b.cagr_min, 1)} ~ {signed(b.cagr_max, 1)}</td>
                        <td>{percent(b.drawdown_median)}</td>
                        <td>{percent(b.drawdown_worst)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </section>
          )}
        </>
      )}
    </>
  )
}

/* ============================================================================
 * 3. 每日任务与前向 (#compare/daily)
 * ============================================================================ */
export function DailyForwardPage({ fail }: { fail: Fail }) {
  const [overview, setOverview] = useState<Row | null>(null)
  const [samplesData, setSamplesData] = useState<Row | null>(null)
  const [trialsData, setTrialsData] = useState<Row | null>(null)
  const [strats, setStrats] = useState<Row[]>([])
  const [draftStratId, setDraftStratId] = useState<string>('')
  const [draft, setDraft] = useState<Row | null>(null)
  const [unlockStratId, setUnlockStratId] = useState<string>('')
  const [preregRef, setPreregRef] = useState<string>('')
  const [copied, setCopied] = useState(false)
  const [busy, setBusy] = useState(false)

  async function loadAll() {
    setBusy(true)
    try {
      const [ov, sp, tr, st] = await Promise.all([
        api<Row>('/overview'),
        api<Row>('/samples'),
        api<Row>('/trials'),
        api<Row[]>('/strategies'),
      ])
      setOverview(ov)
      setSamplesData(sp)
      setTrialsData(tr)
      setStrats(st)
      if (!draftStratId && st.length > 0) setDraftStratId(st[0].id)
      const firstCustom = st.find((x) => !x.preset)
      if (!unlockStratId && firstCustom) setUnlockStratId(firstCustom.id)
    } catch (error) {
      fail(error)
    } finally {
      setBusy(false)
    }
  }

  useEffect(() => {
    void loadAll()
  }, [])

  async function generateDraft() {
    if (!draftStratId) return
    try {
      setDraft(await api<Row>(`/strategies/${draftStratId}/prereg-draft`))
      setCopied(false)
    } catch (error) {
      fail(error)
    }
  }

  async function submitUnlock() {
    const target = strats.find((s) => s.id === unlockStratId)
    if (!target || !target.spec_hash) return
    if (
      !confirm(
        `确认解封策略「${target.spec.name}」（${target.spec_hash.slice(0, 12)}）的留出段？\n每个策略规格只能解封一次，且结果不论好坏都会记入试验账本。`,
      )
    ) {
      return
    }
    try {
      await api('/samples/unlock', {
        method: 'POST',
        body: JSON.stringify({
          spec_hash: target.spec_hash,
          prereg: preregRef,
          strategy: target.spec.name,
        }),
      })
      setPreregRef('')
      await loadAll()
    } catch (error) {
      fail(error)
    }
  }

  const paper = overview?.paper || {}
  const stocks = overview?.stocks || {}
  const fresh = overview?.freshness || {}
  const vol = overview?.volatility || null
  const windows = samplesData?.config?.windows || {}
  const unlocks: Row[] = samplesData?.unlocks || []
  const customStrats = strats.filter((s) => !s.preset)

  return (
    <>
      <div className="page-heading">
        <div>
          <p className="eyebrow">策略比较</p>
          <h1>每日任务与前向结果</h1>
          <p>
            唯一真正的样本外：固定计划任务每日推进的模拟盘（paper）与 E1 影子记录；另含留出段解封登记与预登记草稿生成。
          </p>
        </div>
        <button className="icon-button" aria-label="刷新" onClick={loadAll} disabled={busy}>
          <RefreshCw size={18} className={busy ? 'spin' : ''} />
        </button>
      </div>

      {fresh.stale?.length > 0 && (
        <div className="callout warn">
          <TriangleAlert size={16} />
          <div>
            <strong>前向数据滞后：</strong>
            {fresh.stale.join('、')}停在 {fresh.paper_last || fresh.shadow_last}，按交易日历应已到 {fresh.expected_session}。
          </div>
        </div>
      )}

      <section className="section">
        <div className="section-heading">
          <h2>前向样本外概览</h2>
          <span>
            <a href="#execution/overview">查看完整策略总览 →</a>
          </span>
        </div>
        <div className="stats-band">
          <div className="stat">
            <span>模拟盘（paper）累计</span>
            <strong className={tone(paper.total_return)}>{signed(paper.total_return)}</strong>
            <small>
              {paper.first || '—'} → {paper.last || '—'} · 回撤 {percent(paper.drawdown)}
            </small>
          </div>
          <div className="stat">
            <span>短期波动分位 / 主动偏离</span>
            <strong>
              {vol?.historical ? `P${(vol.historical.percentile * 100).toFixed(1)}` : '—'}
              {vol?.historical?.z_score != null ? ` (${vol.historical.z_score > 0 ? '+' : ''}${vol.historical.z_score.toFixed(1)}σ)` : ''}
            </strong>
            <small>
              {vol?.active_gap == null
                ? '同期限历史对照'
                : `相对静态基准 ${signed(vol.active_gap)} · ${vol.historical?.status_label || ''}`}
            </small>
          </div>
          <div className="stat">
            <span>E1 影子链式净值</span>
            <strong className={tone(stocks.chained_nav - 1)}>{number(stocks.chained_nav, 4)}</strong>
            <small>
              同池 {number(stocks.chained_pool, 4)} · 判读日 {stocks.judgment_date || '—'}
            </small>
          </div>
          <div className="stat">
            <span>试验账本总计</span>
            <strong>{trialsData?.ledger_total ?? '—'}</strong>
            <small>工作台自动记录 {trialsData?.workbench_total ?? 0} 条</small>
          </div>
        </div>

        {vol && (vol.legs || []).length > 0 && (
          <>
            <h3 className="chart-title">
              四腿短期波动与效率比 ER（{vol.window_label} · 历史 P5 = {vol.historical ? signed(vol.historical.p5) : '—'}）
            </h3>
            <div className="table-wrap" style={{ marginBottom: 18 }}>
              <table>
                <thead>
                  <tr>
                    <th>标的</th>
                    <th>区间涨跌</th>
                    <th>20 日年化波动</th>
                    <th>近 1 年波动分位</th>
                    <th>短长波比（10/60）</th>
                    <th>效率比 ER</th>
                    <th>状态</th>
                  </tr>
                </thead>
                <tbody>
                  {vol.legs.map((leg: Row) => (
                    <tr key={leg.code}>
                      <td>
                        <span className="mono">{leg.code}</span> {leg.name}
                      </td>
                      <td className={tone(leg.ret)}>{signed(leg.ret)}</td>
                      <td>{percent(leg.vol_20)}</td>
                      <td>{leg.vol_pct == null ? '—' : `P${(leg.vol_pct * 100).toFixed(0)}`}</td>
                      <td className={leg.vol_ratio != null && leg.vol_ratio >= 1.3 ? 'positive' : ''}>
                        {leg.vol_ratio == null ? '—' : `${leg.vol_ratio.toFixed(2)}×`}
                      </td>
                      <td className="mono">{leg.er == null ? '—' : leg.er.toFixed(2)}</td>
                      <td>
                        <span className={'badge ' + (leg.er != null && leg.er < 0.2 ? 'warn-badge' : '')}>
                          {leg.regime}
                        </span>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </>
        )}

        <h3 className="chart-title">计划任务最近运行（logs/jobs/history.tsv）</h3>
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>时间</th>
                <th>任务</th>
                <th>结果</th>
              </tr>
            </thead>
            <tbody>
              {(fresh.jobs || [])
                .slice()
                .reverse()
                .slice(0, 12)
                .map((row: Row, idx: number) => (
                  <tr key={idx}>
                    <td className="mono">{String(row.at).replace('T', ' ')}</td>
                    <td>{JOB_NAMES[row.job] || row.job}</td>
                    <td>
                      <span className={'status ' + (row.status === '0' ? 'status-done' : 'status-failed')}>
                        {row.status === '0' ? '成功' : `失败（退出码 ${row.status}）`}
                      </span>
                    </td>
                  </tr>
                ))}
              {(fresh.jobs || []).length === 0 && (
                <tr>
                  <td colSpan={3}>暂无计划任务记录。</td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </section>

      <section className="section">
        <div className="section-heading">
          <h2>加入前向跟踪 · 生成预登记草稿</h2>
          <span>只读草稿；加入定时任务仍需在命令行确认</span>
        </div>
        <div className="toolbar-row">
          <label className="field inline">
            <span>选择策略</span>
            <select value={draftStratId} onChange={(e) => setDraftStratId(e.target.value)} style={{ width: 320 }}>
              {strats.map((s) => (
                <option key={s.id} value={s.id}>
                  {s.preset ? '[预设] ' : '[自定义] '}
                  {s.spec.name}
                </option>
              ))}
            </select>
          </label>
          <button className="primary" onClick={generateDraft} disabled={!draftStratId}>
            <FileText size={14} /> 生成预登记草稿
          </button>
          {draft && (
            <button
              onClick={() => {
                navigator.clipboard?.writeText(draft.markdown)
                setCopied(true)
              }}
            >
              <Copy size={14} /> {copied ? '已复制' : '复制 Markdown'}
            </button>
          )}
        </div>
        {draft && (
          <div>
            <p className="subtle-note">
              建议保存路径：<code className="mono">{draft.suggested_file}</code>（按{' '}
              <code>doc/preregistration_template.md</code> 生成，提交 Git 后再用于解封留出段或注册前向任务）。
            </p>
            <pre className="log-view" style={{ maxHeight: 360 }}>
              {draft.markdown}
            </pre>
          </div>
        )}
      </section>

      <section className="section">
        <div className="section-heading">
          <h2>样本窗与留出段解封登记</h2>
          <span>configs/samples.json（网页只读）</span>
        </div>
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>样本段</th>
                <th>区间</th>
                <th>用途与约束</th>
              </tr>
            </thead>
            <tbody>
              {['dev', 'holdout', 'forward'].map((key) => {
                const w = windows[key]
                if (!w) return null
                return (
                  <tr key={key}>
                    <td><strong>{w.label}</strong></td>
                    <td className="mono">{w.start} → {w.end || '持续'}</td>
                    <td>{w.use}</td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>

        <h3 className="chart-title" style={{ marginTop: 18 }}>
          解封留出段（每个自定义策略规格仅限一次）
        </h3>
        {customStrats.length === 0 ? (
          <p className="subtle-note">暂无自定义策略。预设策略的留出段已由旧研究使用，无需解封。</p>
        ) : (
          <div className="toolbar-row">
            <label className="field inline">
              <span>自定义策略</span>
              <select value={unlockStratId} onChange={(e) => setUnlockStratId(e.target.value)} style={{ width: 260 }}>
                {customStrats.map((s) => (
                  <option key={s.id} value={s.id}>
                    {s.spec.name}（{String(s.spec_hash || '').slice(0, 8)}）
                  </option>
                ))}
              </select>
            </label>
            <label className="field inline">
              <span>预登记文件名或提交号</span>
              <input
                value={preregRef}
                onChange={(e) => setPreregRef(e.target.value)}
                placeholder="如 doc/my_protocol_20261206.md 或 commit"
                style={{ width: 290 }}
              />
            </label>
            <button className="danger" onClick={submitUnlock} disabled={!unlockStratId || !preregRef.trim()}>
              <Unlock size={14} /> 解封留出段
            </button>
          </div>
        )}

        {unlocks.length > 0 && (
          <div className="table-wrap" style={{ marginTop: 12 }}>
            <table>
              <thead>
                <tr>
                  <th>时间（UTC）</th>
                  <th>策略</th>
                  <th>规格哈希</th>
                  <th>预登记</th>
                </tr>
              </thead>
              <tbody>
                {unlocks.map((u, i) => (
                  <tr key={i}>
                    <td className="mono">{String(u.at).slice(0, 19).replace('T', ' ')}</td>
                    <td>{u.strategy}</td>
                    <td className="mono">{String(u.spec_hash).slice(0, 12)}</td>
                    <td className="mono">{u.prereg}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>

      <section className="section">
        <div className="section-heading">
          <h2>工作台试验记录（最近 30 条）</h2>
          <span>同步追加至 doc/trial_ledger.md 附表</span>
        </div>
        <div className="table-wrap" style={{ maxHeight: 300 }}>
          <table>
            <thead>
              <tr>
                <th>时间（UTC）</th>
                <th>类别</th>
                <th>对象</th>
                <th>详情</th>
                <th>样本窗</th>
              </tr>
            </thead>
            <tbody>
              {(trialsData?.recent || []).map((t: Row, idx: number) => (
                <tr key={idx}>
                  <td className="mono">{String(t.at).slice(0, 16).replace('T', ' ')}</td>
                  <td><span className="badge">{t.kind}</span></td>
                  <td>{t.what}</td>
                  <td className="mono small">{t.detail}</td>
                  <td>{(t.windows || []).join('、') || '—'}</td>
                </tr>
              ))}
              {(trialsData?.recent || []).length === 0 && (
                <tr>
                  <td colSpan={5}>暂无记录。</td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </section>
    </>
  )
}
