import { useEffect, useState } from 'react'
import { AlertTriangle, RefreshCw } from 'lucide-react'
import { api, number, percent } from './api'
import Chart from './Chart'

type Row = Record<string, any>

const changeNames: Record<string, string> = { held: '持有', in: '换入', new: '新开' }
const decisionNames: Record<string, string> = { rebalance: '再平衡', hold: '持有不动', legacy: '旧日频' }
const jobNames: Record<string, string> = { daily: '每日链（21:30）', e1: '股票影子（20:00）', backup: '备份（22:00）' }

function signed(value: unknown, digits = 2) {
  if (typeof value !== 'number' || !Number.isFinite(value)) return '—'
  return (value > 0 ? '+' : '') + percent(value, digits)
}

function tone(value: unknown) {
  return typeof value === 'number' && Number.isFinite(value) ? (value > 0 ? 'positive' : value < 0 ? 'negative' : '') : ''
}

export default function OverviewPage({ fail }: { fail: (error: unknown) => void }) {
  const [data, setData] = useState<Row | null>(null)
  const [busy, setBusy] = useState(false)

  async function load() {
    setBusy(true)
    try {
      setData(await api<Row>('/overview'))
    } catch (error) {
      fail(error)
    } finally {
      setBusy(false)
    }
  }

  useEffect(() => {
    void load()
  }, [])

  const strategy = data?.strategy || {}
  const paper = data?.paper || {}
  const backtest = data?.backtest || {}
  const allocation = data?.allocation || {}
  const stocks = data?.stocks || {}
  const fresh = data?.freshness || {}
  const regime = data?.regime || null
  const vol = data?.volatility || null
  const legNames: Record<string, string> = Object.fromEntries(
    (strategy.legs || []).map((leg: Row) => [leg.code, leg.name]),
  )
  const spread =
    typeof stocks.chained_nav === 'number' && typeof stocks.chained_pool === 'number'
      ? stocks.chained_nav - stocks.chained_pool
      : null

  return (
    <>
      <div className="page-heading">
        <div>
          <p className="eyebrow">策略总览</p>
          <h1>策略效果与今日推荐</h1>
          <p>一页看完：配置策略跑得怎么样、今天该持有什么、股票影子选了哪些、这些数字能说明什么不能说明什么。</p>
        </div>
        <button className="icon-button" aria-label="刷新" onClick={load} disabled={busy}>
          <RefreshCw size={18} className={busy ? 'spin' : ''} />
        </button>
      </div>

      {!data ? (
        <section className="section">
          <p className="empty">{busy ? '读取中…' : '没有数据。'}</p>
        </section>
      ) : (
        <>
          {fresh.stale?.length > 0 && (
            <div className="callout warn" role="status">
              <AlertTriangle size={16} />
              <div>
                <strong>数据不是最新的：</strong>
                {fresh.stale.join('、')}停在 {fresh.paper_last || fresh.shadow_last}，按交易日历应已到{' '}
                {fresh.expected_session}。自动任务已改为 Windows 计划任务（交易日 20:00 / 21:30 / 22:00），
                下一次运行后会自动更新。
              </div>
            </div>
          )}

          <section className="section">
            <div className="section-heading">
              <h2>配置策略 · {strategy.name}</h2>
              <span>只出信号、不下单</span>
            </div>
            <p className="subtle-note">{strategy.rule}</p>
            <div className="leg-strip">
              {(strategy.legs || []).map((leg: Row) => (
                <span key={leg.code} className="leg">
                  <b>{leg.code}</b> {leg.name} <small>{leg.share}</small>
                </span>
              ))}
            </div>
            <div className="stats-band five">
              <div className="stat">
                <span>历史回测年化</span>
                <strong className={tone(backtest.annualised)}>{signed(backtest.annualised)}</strong>
                <small>
                  {backtest.first} → {backtest.last} · 单一起点
                </small>
              </div>
              <div className="stat">
                <span>回测最差回撤</span>
                <strong>{percent(backtest.worst_drawdown)}</strong>
                <small>累计 {signed(backtest.total_return, 1)}</small>
              </div>
              <div className="stat">
                <span>模拟盘累计</span>
                <strong className={tone(paper.total_return)}>{signed(paper.total_return)}</strong>
                <small>
                  {paper.first} 起 · {number(paper.days)} 个交易日
                </small>
              </div>
              <div className="stat">
                <span>模拟盘当前回撤</span>
                <strong>{percent(paper.drawdown)}</strong>
                <small>楼层在 −10%</small>
              </div>
              <div className="stat">
                <span>利率档</span>
                <strong>{regime ? regime.bucket : '—'}</strong>
                <small>
                  {regime
                    ? `10y ${number(regime.y10, 2)}%（${regime.as_of}）· 同档中位 ${percent(regime.daily_median)}`
                    : '利率缓存不可读'}
                </small>
              </div>
            </div>
            <div className="two-charts">
              <div>
                <h3 className="chart-title">历史回测净值（本金 = 1）</h3>
                <Chart x={backtest.dates || []} series={[{ name: '回测净值', values: backtest.navs || [] }]} />
              </div>
              <div>
                <h3 className="chart-title">历史回测回撤</h3>
                <Chart
                  x={backtest.dates || []}
                  series={[{ name: '回撤', values: backtest.drawdowns || [] }]}
                  percentage
                />
              </div>
            </div>
            <p className="subtle-note">{backtest.note}。{paper.note}。</p>
          </section>

          {vol && (
            <section className="section">
              <div className="section-heading">
                <h2>短期波动监控（{vol.window_label}）</h2>
                <span>
                  {vol.historical ? (
                    <span
                      className={
                        'status ' +
                        (vol.historical.status === 'alert'
                          ? 'status-failed'
                          : vol.historical.status === 'watch'
                            ? 'status-queued'
                            : 'status-done')
                      }
                    >
                      {vol.historical.status_label}
                    </span>
                  ) : (
                    `截至 ${vol.as_of}`
                  )}
                </span>
              </div>
              <div className="stats-band">
                <div className="stat">
                  <span>同期限历史分位</span>
                  <strong>
                    {vol.historical ? `P${(vol.historical.percentile * 100).toFixed(1)}` : '—'}
                  </strong>
                  <small>
                    {vol.historical
                      ? `历史 ${vol.historical.samples} 个窗口：P5 ${signed(vol.historical.p5)} / 中位 ${signed(vol.historical.p50)}`
                      : '回测样本不足'}
                  </small>
                </div>
                <div className="stat">
                  <span>波动率归一化（σ 倍数）</span>
                  <strong className={tone(vol.historical?.z_score)}>
                    {vol.historical?.z_score == null
                      ? '—'
                      : `${vol.historical.z_score > 0 ? '+' : ''}${vol.historical.z_score.toFixed(2)}σ`}
                  </strong>
                  <small>
                    {vol.historical
                      ? `同窗 1σ = ±${percent(vol.historical.horizon_sigma)}（年化波动 ${percent(vol.historical.ann_vol)}）`
                      : '—'}
                  </small>
                </div>
                <div className="stat">
                  <span>相对静态持仓偏离</span>
                  <strong className={tone(vol.active_gap)}>{signed(vol.active_gap)}</strong>
                  <small>
                    {vol.static_return == null
                      ? '—'
                      : `建仓不动 ${signed(vol.static_return)} · 锯齿估算 ${signed(vol.whipsaw_est)}`}
                  </small>
                </div>
                <div className="stat">
                  <span>历史同窗最差</span>
                  <strong>{vol.historical ? signed(vol.historical.worst) : '—'}</strong>
                  <small>{vol.historical ? `P1 ${signed(vol.historical.p1)} · 跌破 P5 再排查` : '—'}</small>
                </div>
              </div>
              {(vol.legs || []).length > 0 && (
                <div className="table-wrap">
                  <table>
                    <thead>
                      <tr>
                        <th>标的</th>
                        <th>区间涨跌</th>
                        <th>20 日年化波动</th>
                        <th>近 1 年波动分位</th>
                        <th>短长波比（10/60）</th>
                        <th>效率比 ER（0=拉锯 1=趋势）</th>
                        <th>行情状态</th>
                      </tr>
                    </thead>
                    <tbody>
                      {vol.legs.map((row: Row) => (
                        <tr key={row.code}>
                          <td>
                            <span className="mono">{row.code}</span> {row.name}
                          </td>
                          <td className={tone(row.ret)}>{signed(row.ret)}</td>
                          <td>{percent(row.vol_20)}</td>
                          <td>{row.vol_pct == null ? '—' : `P${(row.vol_pct * 100).toFixed(0)}`}</td>
                          <td className={row.vol_ratio != null && row.vol_ratio >= 1.3 ? 'positive' : ''}>
                            {row.vol_ratio == null ? '—' : `${row.vol_ratio.toFixed(2)}×`}
                          </td>
                          <td className="mono">{row.er == null ? '—' : row.er.toFixed(2)}</td>
                          <td>
                            <span className={'badge ' + (row.er != null && row.er < 0.2 ? 'warn-badge' : '')}>
                              {row.regime}
                            </span>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
              <p className="subtle-note">
                效率比 ER = |净涨跌| ÷ 每日绝对涨跌之和。ER &lt; 0.20 表示原地剧烈拉锯，是 CPPI 锯齿费最高的环境；同期限分位未破 P5 前一般视为正常噪音。
              </p>
            </section>
          )}

          <section className="section">
            <div className="section-heading">
              <h2>该期待多少</h2>
              <span>回测口径，不是承诺</span>
            </div>
            <div className="table-wrap">
              <table>
                <tbody>
                  {(strategy.expectations || []).map((row: Row) => (
                    <tr key={row.label}>
                      <th>{row.label}</th>
                      <td>
                        <strong>{row.value}</strong>
                      </td>
                      <td className="muted">{row.note}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>

          <section className="section">
            <div className="section-heading">
              <h2>今日 ETF 配置（模拟盘）</h2>
              <span>
                {allocation.error
                  ? '建议暂不可用'
                  : `数据截至 ${allocation.as_of} · ${allocation.action === 'hold' ? '带宽内，持有不动' : '需要调仓'}`}
              </span>
            </div>
            {allocation.error ? (
              <p className="empty">{allocation.error}</p>
            ) : (
              <>
                <div className="stats-band">
                  <div className="stat">
                    <span>风险腿目标</span>
                    <strong>{percent(allocation.risky_target)}</strong>
                    <small>现在 {percent(allocation.risky_now)}</small>
                  </div>
                  <div className="stat">
                    <span>账本净值</span>
                    <strong>{number(allocation.nav, 0)}</strong>
                    <small>回撤 {percent(allocation.drawdown)}</small>
                  </div>
                  <div className="stat">
                    <span>决策</span>
                    <strong>{allocation.action === 'hold' ? '持有' : '调仓'}</strong>
                    <small>不交易带 5%</small>
                  </div>
                  <div className="stat">
                    <span>实盘</span>
                    <strong>未建仓</strong>
                    <small>{data.live?.note}</small>
                  </div>
                </div>
                <div className="table-wrap">
                  <table>
                    <thead>
                      <tr>
                        <th>代码</th>
                        <th>名称</th>
                        <th>目标权重</th>
                        <th>现价</th>
                        <th>持有份额</th>
                        <th>目标份额</th>
                        <th>差额</th>
                      </tr>
                    </thead>
                    <tbody>
                      {(allocation.sleeves || []).map((row: Row) => (
                        <tr key={row.code}>
                          <td className="mono">{row.code}</td>
                          <td>{legNames[row.code] || '—'}</td>
                          <td>{percent(row.weight)}</td>
                          <td>{number(row.price, 3)}</td>
                          <td>{number(row.held)}</td>
                          <td>{number(row.target_shares)}</td>
                          <td>
                            {allocation.action === 'hold' || row.delta === 0
                              ? '—'
                              : (row.delta > 0 ? '+' : '') + number(row.delta)}
                            {row.circuit_breaker ? <span className="badge warn-badge">{row.circuit_breaker}</span> : null}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
                {(allocation.warnings || []).length > 0 && (
                  <ul className="subtle-note">
                    {allocation.warnings.map((text: string) => (
                      <li key={text}>{text}</li>
                    ))}
                  </ul>
                )}
              </>
            )}
          </section>

          <section className="section">
            <div className="section-heading">
              <h2>股票推荐 · E1 影子名单</h2>
              <span>
                面板 {stocks.panel_date || '—'} · {decisionNames[stocks.decision] || stocks.decision || '—'}
                {stocks.sessions_held != null ? ` · 已持有 ${stocks.sessions_held} 个交易日` : ''}
              </span>
            </div>
            <div className="callout">
              <AlertTriangle size={16} />
              <div>{stocks.caveat}</div>
            </div>
            <div className="stats-band">
              <div className="stat">
                <span>影子链式净值</span>
                <strong className={tone(stocks.chained_nav - 1)}>{number(stocks.chained_nav, 4)}</strong>
                <small>入场 {stocks.entry_date || '—'}</small>
              </div>
              <div className="stat">
                <span>同池等权</span>
                <strong className={tone(stocks.chained_pool - 1)}>{number(stocks.chained_pool, 4)}</strong>
                <small>
                  相对差 <b className={tone(spread)}>{signed(spread)}</b>
                </small>
              </div>
              <div className="stat">
                <span>沪深300</span>
                <strong className={tone(stocks.chained_hs300 - 1)}>{number(stocks.chained_hs300, 4)}</strong>
                <small>同期</small>
              </div>
              <div className="stat">
                <span>第一期判读</span>
                <strong>{stocks.judgment_date || '—'}</strong>
                <small>入场后第 20 个交易日</small>
              </div>
            </div>
            <p className="subtle-note">{stocks.judgment_rule}</p>
            <div className="chart-section">
              <Chart
                x={stocks.curve?.dates || []}
                series={[
                  { name: '影子名单', values: stocks.curve?.book || [] },
                  { name: '同池等权', values: stocks.curve?.pool || [] },
                  { name: '沪深300', values: stocks.curve?.hs300 || [] },
                ]}
                height={240}
              />
            </div>
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>名次</th>
                    <th>代码</th>
                    <th>名称</th>
                    <th>分数（越低越优先）</th>
                    <th>状态</th>
                  </tr>
                </thead>
                <tbody>
                  {(stocks.names || []).map((item: Row, index: number) => (
                    <tr key={item.code}>
                      <td>{index + 1}</td>
                      <td className="mono">{item.code}</td>
                      <td>{item.name || '—'}</td>
                      <td>{item.score === null ? '—' : number(item.score, 4)}</td>
                      <td>{changeNames[item.change] || item.change}</td>
                    </tr>
                  ))}
                  {(stocks.names || []).length === 0 && (
                    <tr>
                      <td colSpan={5}>还没有名单。</td>
                    </tr>
                  )}
                </tbody>
              </table>
            </div>
          </section>

          <section className="section">
            <div className="section-heading">
              <h2>运行状态</h2>
              <span>计划任务最近的运行（logs/jobs/history.tsv）</span>
            </div>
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
                    .map((row: Row, index: number) => (
                      <tr key={index}>
                        <td>{String(row.at).replace('T', ' ')}</td>
                        <td>{jobNames[row.job] || row.job}</td>
                        <td className={row.status === '0' ? '' : 'positive'}>
                          {row.status === '0' ? '成功' : `失败（退出码 ${row.status}）`}
                        </td>
                      </tr>
                    ))}
                  {(fresh.jobs || []).length === 0 && (
                    <tr>
                      <td colSpan={3}>计划任务还没有运行过。</td>
                    </tr>
                  )}
                </tbody>
              </table>
            </div>
            <p className="subtle-note">
              已停止记录：
              {(data.stopped || []).map((row: Row) => `${row.name}（${row.since} 起）`).join('；')}。
              规则冻结，判据不变，需要时可按原规则一次性重算。
            </p>
          </section>
        </>
      )}
    </>
  )
}
