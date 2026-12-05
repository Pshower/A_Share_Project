import { useEffect, useMemo, useState } from 'react'
import { Copy, Play, Save, Trash2 } from 'lucide-react'
import { api, number, percent } from './api'
import Chart from './Chart'

type Row = Record<string, any>
type Fail = (error: unknown) => void

const KIND_NAMES: Record<string, string> = { allocation: '资产配置', selection: '选股' }
const SIGNAL_NAMES: Record<string, string> = {
  static: '固定权重',
  dynamic: '估计权重',
  score: '特征打分',
  linear: '线性模型（Ridge）',
  random: '随机（对照）',
  pool_equal: '全池等权（参照）',
}
const WINDOW_NAMES: Record<string, string> = { dev: '开发段', holdout: '留出段', forward: '前向段' }
const clone = (value: any) => JSON.parse(JSON.stringify(value))

function rebalanceText(r: Row = {}) {
  if (r.daily) return '每天检查'
  if (r.monthly) return '每月首个交易日'
  if (r.every_sessions >= 100000) return '买入后不调'
  return `每 ${r.every_sessions} 个交易日`
}

function summary(spec: Row) {
  if (spec.kind === 'allocation') {
    const o = spec.overlay || {}
    if (o.type === 'cppi') return `CPPI 楼层 ${o.floor} · 倍数 ${o.multiplier} · 带宽 ${percent(o.band, 0)}`
    if (spec.signal?.type === 'dynamic') return `${spec.signal.method} · 估计窗 ${spec.signal.window} 日`
    return Object.entries(spec.signal?.weights || {})
      .map(([c, w]) => `${c} ${percent(w as number, 0)}`)
      .join(' · ')
  }
  return `${SIGNAL_NAMES[spec.signal?.type] || ''}${spec.signal?.type === 'linear' && spec.signal?.model_id ? ` ${spec.signal.model_id}` : ''} · top ${spec.portfolio?.top_k ?? '—'} · ${spec.universe?.dataset}`
}

export default function StrategyPage({ selected, fail }: { selected?: string; fail: Fail }) {
  const [rows, setRows] = useState<Row[]>([])
  const [tab, setTab] = useState<'spec' | 'backtest' | 'signal'>('spec')
  const [draft, setDraft] = useState<Row | null>(null)
  const [draftFrom, setDraftFrom] = useState<string | null>(null)

  async function load() {
    try {
      setRows(await api<Row[]>('/strategies'))
    } catch (error) {
      fail(error)
    }
  }
  useEffect(() => {
    void load()
  }, [])
  useEffect(() => {
    setDraft(null)
    setTab('spec')
  }, [selected])

  const current = rows.find((r) => r.id === selected) || null

  function copy(row: Row) {
    const spec = clone(row.spec)
    spec.name = `${spec.name}（副本）`
    setDraft(spec)
    setDraftFrom(row.id)
    setTab('spec')
  }

  return (
    <>
      <div className="page-heading">
        <div>
          <p className="eyebrow">投资策略</p>
          <h1>策略定义与交易规则</h1>
          <p>每个策略是一份规格：标的、信号、组合构造、调仓节奏、交易规则、风控。预设不可修改，复制后改成自己的版本再回测。</p>
        </div>
      </div>
      <div className="strategy-layout">
        <aside className="strategy-list">
          {['预设', '自定义'].map((group) => (
            <div key={group}>
              <div className="nav-caption dark">{group}</div>
              {rows
                .filter((r) => (group === '预设') === r.preset)
                .map((r) => (
                  <a
                    key={r.id}
                    href={`#strategy/list/${r.id}`}
                    className={'strategy-card ' + (r.id === selected ? 'active' : '')}
                  >
                    <strong>{r.spec.name}</strong>
                    <small>
                      {KIND_NAMES[r.spec.kind]} · {summary(r.spec)}
                    </small>
                    {r.latest ? (
                      <span className="card-metrics">
                        年化 {percent(r.latest.metrics?.cagr)} · 回撤 {percent(r.latest.metrics?.max_drawdown)}
                      </span>
                    ) : (
                      <span className="card-metrics muted">尚未回测</span>
                    )}
                  </a>
                ))}
              {group === '自定义' && !rows.some((r) => !r.preset) && (
                <p className="subtle-note">还没有自定义策略：选一个预设，点“复制为新策略”。</p>
              )}
            </div>
          ))}
        </aside>
        <section className="strategy-detail">
          {draft ? (
            <Editor
              spec={draft}
              copiedFrom={draftFrom}
              onCancel={() => setDraft(null)}
              onSaved={async (id: string) => {
                setDraft(null)
                await load()
                location.hash = `#strategy/list/${id}`
              }}
              fail={fail}
            />
          ) : current ? (
            <>
              <div className="section-heading">
                <h2>{current.spec.name}</h2>
                <span className="mono small">{String(current.spec_hash || '').slice(0, 12)}</span>
              </div>
              <div className="tabs">
                {(
                  [
                    ['spec', '规格'],
                    ['backtest', '回测'],
                    ['signal', '今日信号'],
                  ] as const
                ).map(([id, name]) => (
                  <button key={id} className={'tab ' + (tab === id ? 'active' : '')} onClick={() => setTab(id)}>
                    {name}
                  </button>
                ))}
              </div>
              {tab === 'spec' && (
                <SpecView
                  row={current}
                  onCopy={() => copy(current)}
                  onEdit={() => {
                    setDraft(clone(current.spec))
                    setDraftFrom(current.id)
                  }}
                  onDelete={async () => {
                    if (!confirm('删除这个自定义策略？已有回测结果会保留。')) return
                    await api(`/strategies/${current.id}/delete`, { method: 'POST' }).catch(fail)
                    await load()
                    location.hash = '#strategy/list'
                  }}
                />
              )}
              {tab === 'backtest' && <Backtests row={current} fail={fail} />}
              {tab === 'signal' && <Signal row={current} fail={fail} />}
            </>
          ) : (
            <p className="empty">从左侧选择一个策略。</p>
          )}
        </section>
      </div>
    </>
  )
}

/* ------------------------------------------------------------------ 规格（只读） */
function SpecView({ row, onCopy, onEdit, onDelete }: Row) {
  const s = row.spec
  const t = s.trading || {}
  const items: [string, string][] = [
    ['类型', KIND_NAMES[s.kind]],
    [
      '标的',
      s.kind === 'allocation' ? (s.universe?.codes || []).join('、') : `特征面板 ${s.universe?.dataset}`,
    ],
    ['信号', `${SIGNAL_NAMES[s.signal?.type] || s.signal?.type}：${summary(s)}`],
    ...(s.kind === 'selection'
      ? ([['组合构造', `买前 ${s.portfolio?.top_k} 名，跌出前 ${s.portfolio?.buffer ?? 2 * s.portfolio?.top_k} 名才换，等权`]] as [string, string][])
      : []),
    ['调仓', rebalanceText(s.rebalance)],
    [
      '交易规则',
      t.fidelity === 'weight'
        ? `权重级（近似）：按换手计成本，单边 ${(t.cost_per_side * 10000).toFixed(0)}bp；收盘成交`
        : `股数级：${t.execution === 'next_open' ? '次日开盘' : '当日收盘'}成交 · ${t.lot} 股一手 · 佣金 ${(t.commission * 10000).toFixed(1)}‱ 最低 ${t.min_commission} 元 · 卖出印花税 ${(t.sell_tax * 1000).toFixed(1)}‰（ETF 免） · 滑点 ${(t.slippage * 10000).toFixed(0)}bp`,
    ],
    ['本金', number(s.capital)],
    ['说明', s.note || '—'],
  ]
  return (
    <>
      <div className="table-wrap">
        <table>
          <tbody>
            {items.map(([k, v]) => (
              <tr key={k}>
                <th>{k}</th>
                <td>{v}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <div className="form-actions">
        {row.preset ? (
          <button className="primary" onClick={onCopy}>
            <Copy size={15} /> 复制为新策略
          </button>
        ) : (
          <>
            <button onClick={onDelete}>
              <Trash2 size={15} /> 删除
            </button>
            <button onClick={onCopy}>
              <Copy size={15} /> 复制
            </button>
            <button className="primary" onClick={onEdit}>
              修改
            </button>
          </>
        )}
      </div>
      <details className="subtle-note">
        <summary>完整规格 JSON</summary>
        <pre className="log-view">{JSON.stringify(s, null, 2)}</pre>
      </details>
    </>
  )
}

/* ------------------------------------------------------------------ 编辑器 */
function Num({ label, value, onChange, step = 'any', hint }: Row) {
  return (
    <label className="field">
      <span>
        {label}
        {hint && <small className="muted"> · {hint}</small>}
      </span>
      <input type="number" step={step} value={value ?? ''} onChange={(e) => onChange(e.target.value === '' ? null : Number(e.target.value))} />
    </label>
  )
}

function Editor({ spec, copiedFrom, onCancel, onSaved, fail }: Row) {
  const [s, setS] = useState<Row>(spec)
  const [check, setCheck] = useState<Row | null>(null)
  const [saving, setSaving] = useState(false)
  const [modelsList, setModelsList] = useState<Row[]>([])
  const [featureSets, setFeatureSets] = useState<Row[]>([])
  const set = (path: string[], value: any) => {
    const next = clone(s)
    let node = next
    for (const key of path.slice(0, -1)) node = node[key] = node[key] ?? {}
    node[path[path.length - 1]] = value
    setS(next)
  }

  useEffect(() => {
    api<Row[]>('/models').then(setModelsList).catch(() => {})
    api<Row[]>('/features/sets')
      .then((rows) => setFeatureSets(rows.filter((r) => r.built && r.dataset)))
      .catch(() => {})
  }, [])

  useEffect(() => {
    const timer = setTimeout(() => {
      api<Row>('/strategies/check', { method: 'POST', body: JSON.stringify({ spec: s }) })
        .then(setCheck)
        .catch(fail)
    }, 300)
    return () => clearTimeout(timer)
  }, [s])

  const isAlloc = s.kind === 'allocation'
  const codes: string[] = s.universe?.codes || []
  const cppi = s.overlay?.type === 'cppi'
  const rebalanceMode = s.rebalance?.daily ? 'daily' : s.rebalance?.monthly ? 'monthly' : 'every'

  async function save() {
    setSaving(true)
    try {
      const id = copiedFrom && copiedFrom.startsWith('s_') && !String(s.name).endsWith('（副本）') ? copiedFrom : undefined
      const saved = await api<Row>('/strategies', {
        method: 'POST',
        body: JSON.stringify({ spec: s, id, copied_from: copiedFrom }),
      })
      onSaved(saved.id)
    } catch (error) {
      fail(error)
    } finally {
      setSaving(false)
    }
  }

  return (
    <div className="editor">
      <label className="field">
        <span>策略名称</span>
        <input value={s.name || ''} onChange={(e) => set(['name'], e.target.value)} />
      </label>

      <h3>① 标的</h3>
      {isAlloc ? (
        <label className="field">
          <span>ETF 代码（空格分隔）</span>
          <input
            value={codes.join(' ')}
            onChange={(e) => set(['universe', 'codes'], Array.from(new Set(e.target.value.match(/\d{6}/g) || [])))}
          />
        </label>
      ) : (
        <label className="field">
          <span>特征面板（data/clean 下的目录）</span>
          {featureSets.length > 0 ? (
            <select value={s.universe?.dataset || ''} onChange={(e) => set(['universe', 'dataset'], e.target.value)}>
              {!featureSets.some((f) => f.dataset === s.universe?.dataset) && s.universe?.dataset && (
                <option value={s.universe.dataset}>{s.universe.dataset}</option>
              )}
              {featureSets.map((f) => (
                <option key={f.id} value={f.dataset}>
                  {f.name}（{f.dataset}）
                </option>
              ))}
            </select>
          ) : (
            <input value={s.universe?.dataset || ''} onChange={(e) => set(['universe', 'dataset'], e.target.value)} />
          )}
        </label>
      )}

      <h3>② 信号</h3>
      {isAlloc ? (
        <>
          <div className="button-group">
            {['static', 'dynamic'].map((t) => (
              <button key={t} className={s.signal?.type === t ? 'primary' : ''} onClick={() => set(['signal'], t === 'static' ? { type: 'static', weights: {} } : { type: 'dynamic', method: 'minvar', window: 504, grid_step: 0.1, tail: 0.05 })}>
                {SIGNAL_NAMES[t]}
              </button>
            ))}
          </div>
          {s.signal?.type === 'static' && !cppi && (
            <div className="field-grid">
              {codes.map((code) => (
                <Num
                  key={code}
                  label={`${code} 权重`}
                  value={s.signal.weights?.[code] ?? 0}
                  onChange={(v: number) => set(['signal', 'weights', code], v ?? 0)}
                />
              ))}
            </div>
          )}
          {s.signal?.type === 'dynamic' && (
            <div className="field-grid">
              <label className="field">
                <span>方法</span>
                <select value={s.signal.method} onChange={(e) => set(['signal', 'method'], e.target.value)}>
                  <option value="invvol">逆波动</option>
                  <option value="minvar">最小方差</option>
                  <option value="cvar">最小 CVaR</option>
                </select>
              </label>
              <Num label="估计窗（交易日）" value={s.signal.window} step="1" onChange={(v: number) => set(['signal', 'window'], v)} />
              <Num label="网格步长" value={s.signal.grid_step} onChange={(v: number) => set(['signal', 'grid_step'], v)} />
            </div>
          )}
        </>
      ) : (
        <div className="field-grid">
          <label className="field">
            <span>信号类型</span>
            <select
              value={s.signal?.type}
              onChange={(e) => {
                const t = e.target.value
                if (t === 'random') set(['signal'], { type: 'random', seed: 0 })
                else if (t === 'linear') {
                  const first = modelsList[0]
                  const next = clone(s)
                  next.signal = { type: 'linear', model_id: first?.id || '' }
                  if (first?.dataset) next.universe = { dataset: first.dataset }
                  setS(next)
                } else set(['signal'], { type: t, features: 'all' })
              }}
            >
              <option value="score">特征打分（反转方向等权）</option>
              <option value="linear">线性模型（已训练 Ridge）</option>
              <option value="random">随机（对照）</option>
            </select>
          </label>
          {s.signal?.type === 'random' && <Num label="随机种子" value={s.signal.seed} step="1" onChange={(v: number) => set(['signal', 'seed'], v)} />}
          {s.signal?.type === 'linear' && (
            <label className="field">
              <span>选择线性模型</span>
              <select
                value={s.signal.model_id || ''}
                onChange={(e) => {
                  const mid = e.target.value
                  const found = modelsList.find((m) => m.id === mid)
                  const next = clone(s)
                  next.signal = { type: 'linear', model_id: mid }
                  if (found?.dataset) next.universe = { dataset: found.dataset }
                  setS(next)
                }}
              >
                <option value="">请选择已训练模型…</option>
                {modelsList.map((m) => (
                  <option key={m.id} value={m.id}>
                    {m.name}（{m.id} · OOS IC {m.oos_ic_mean ?? '—'}）
                  </option>
                ))}
              </select>
            </label>
          )}
          {s.signal?.type === 'linear' && modelsList.length === 0 && (
            <p className="subtle-note">
              还没有线性模型：请先到 <a href="#features/models">特征工程 → 线性模型</a> 训练。
            </p>
          )}
        </div>
      )}

      {!isAlloc && (
        <>
          <h3>③ 组合构造</h3>
          <div className="field-grid">
            <Num label="持有只数 top K" value={s.portfolio?.top_k} step="1" onChange={(v: number) => set(['portfolio', 'top_k'], v)} />
            <Num label="缓冲带（跌出前 N 名才换）" value={s.portfolio?.buffer} step="1" onChange={(v: number) => set(['portfolio', 'buffer'], v)} hint="空 = 2 × K" />
          </div>
        </>
      )}

      <h3>{isAlloc ? '③' : '④'} 调仓节奏</h3>
      <div className="field-grid">
        <label className="field">
          <span>方式</span>
          <select
            value={rebalanceMode}
            onChange={(e) =>
              set(['rebalance'], e.target.value === 'daily' ? { daily: true } : e.target.value === 'monthly' ? { monthly: true } : { every_sessions: 20 })
            }
          >
            <option value="daily">每天检查</option>
            <option value="monthly">每月首个交易日</option>
            <option value="every">每 N 个交易日</option>
          </select>
        </label>
        {rebalanceMode === 'every' && (
          <Num label="N" value={s.rebalance?.every_sessions} step="1" onChange={(v: number) => set(['rebalance'], { every_sessions: v })} />
        )}
      </div>

      <h3>{isAlloc ? '④' : '⑤'} 交易规则</h3>
      <div className="field-grid">
        {isAlloc && (
          <label className="field">
            <span>精度</span>
            <select value={s.trading?.fidelity} onChange={(e) => set(['trading', 'fidelity'], e.target.value)}>
              <option value="share">股数级（真实整手、最低佣金）</option>
              <option value="weight">权重级（快，近似）</option>
            </select>
          </label>
        )}
        {s.trading?.fidelity === 'weight' ? (
          <Num label="单边成本" value={s.trading?.cost_per_side} onChange={(v: number) => set(['trading', 'cost_per_side'], v)} hint="0.0013 = 13bp" />
        ) : (
          <>
            <Num label="整手（股）" value={s.trading?.lot} step="1" onChange={(v: number) => set(['trading', 'lot'], v)} />
            <Num label="佣金率" value={s.trading?.commission} onChange={(v: number) => set(['trading', 'commission'], v)} hint="0.0003 = 万三" />
            <Num label="最低佣金（元）" value={s.trading?.min_commission} onChange={(v: number) => set(['trading', 'min_commission'], v)} />
            <Num label="卖出印花税" value={s.trading?.sell_tax} onChange={(v: number) => set(['trading', 'sell_tax'], v)} hint="股票 0.0005，ETF 自动免" />
            <Num label="滑点" value={s.trading?.slippage} onChange={(v: number) => set(['trading', 'slippage'], v)} hint="0.001 = 10bp" />
          </>
        )}
        <Num label="本金（元）" value={s.capital} step="10000" onChange={(v: number) => set(['capital'], v)} />
      </div>
      <p className="subtle-note">
        成交时点：{isAlloc ? 'ETF 配置按当日收盘成交（只有收盘价历史）' : '选股信号用当日收盘数据算出，固定在次日开盘成交'}。
      </p>

      {isAlloc && (
        <>
          <h3>⑤ 风控叠加</h3>
          <div className="button-group">
            {['none', 'cppi'].map((t) => (
              <button
                key={t}
                className={(s.overlay?.type || 'none') === t ? 'primary' : ''}
                onClick={() =>
                  set(['overlay'], t === 'none' ? { type: 'none' } : { type: 'cppi', floor: 0.9, multiplier: 6, band: 0.05, risky: s.overlay?.risky || {}, safe: s.overlay?.safe || codes[codes.length - 1] })
                }
              >
                {t === 'none' ? '无' : 'CPPI'}
              </button>
            ))}
          </div>
          {cppi && (
            <>
              <div className="field-grid">
                <Num label="楼层（峰值的比例）" value={s.overlay.floor} onChange={(v: number) => set(['overlay', 'floor'], v)} />
                <Num label="倍数" value={s.overlay.multiplier} onChange={(v: number) => set(['overlay', 'multiplier'], v)} />
                <Num label="不交易带" value={s.overlay.band} onChange={(v: number) => set(['overlay', 'band'], v)} />
                <label className="field">
                  <span>安全腿</span>
                  <select value={s.overlay.safe} onChange={(e) => set(['overlay', 'safe'], e.target.value)}>
                    {codes.map((c) => (
                      <option key={c}>{c}</option>
                    ))}
                  </select>
                </label>
              </div>
              <div className="field-grid">
                {codes
                  .filter((c) => c !== s.overlay.safe)
                  .map((code) => (
                    <Num key={code} label={`${code} 占风险腿`} value={s.overlay.risky?.[code] ?? 0} onChange={(v: number) => set(['overlay', 'risky', code], v ?? 0)} />
                  ))}
              </div>
            </>
          )}
        </>
      )}

      <div className={'callout ' + (check && !check.ok ? 'warn' : '')}>
        <div>
          {check == null
            ? '校验中…'
            : check.ok
              ? `规格有效 · 哈希 ${check.spec_hash.slice(0, 12)}${check.preset ? ' · 与预设完全相同（回测会按预设复现）' : ' · 新策略：回测只用开发段（≤ 2024-12-31）'}`
              : `规格无效：${check.error}`}
        </div>
      </div>
      <div className="form-actions">
        <button onClick={onCancel}>取消</button>
        <button className="primary" onClick={save} disabled={!check?.ok || saving}>
          <Save size={15} /> 保存
        </button>
      </div>
    </div>
  )
}

/* ------------------------------------------------------------------ 回测 */
function Backtests({ row, fail }: { row: Row; fail: Fail }) {
  const [runs, setRuns] = useState<Row[]>([])
  const [start, setStart] = useState('')
  const [end, setEnd] = useState('')
  const [sweep, setSweep] = useState(false)
  const [picked, setPicked] = useState<Row | null>(null)
  const [nav, setNav] = useState<Row | null>(null)

  async function load() {
    try {
      const all = await api<Row[]>('/backtests')
      setRuns(all.filter((r) => r.spec_hash === row.spec_hash))
    } catch (error) {
      fail(error)
    }
  }
  useEffect(() => {
    void load()
    const timer = setInterval(load, 5000)
    return () => clearInterval(timer)
  }, [row.spec_hash])
  useEffect(() => {
    if (!picked) return setNav(null)
    api<Row>(`/backtests/${picked.run_id}/nav`).then(setNav).catch(fail)
  }, [picked])

  async function submit() {
    const params: Row = { sweep }
    if (row.preset) params.preset = row.id
    else params.spec = row.spec
    if (start) params.start = start
    if (end) params.end = end
    try {
      const job = await api<Row>('/jobs', { method: 'POST', body: JSON.stringify({ kind: 'backtest', params }) })
      alert(`已提交后台任务：${job.label}\n完成后结果会出现在下表（也可在“数据展示 → 后台任务”看日志）。`)
    } catch (error) {
      fail(error)
    }
  }

  const ref = row.spec.reference || {}
  return (
    <>
      <div className="field-grid three">
        <label className="field">
          <span>开始日期（空 = {row.preset ? ref.start || '默认' : '2016-01-04'}）</span>
          <input type="date" value={start} onChange={(e) => setStart(e.target.value)} />
        </label>
        <label className="field">
          <span>结束日期（空 = {row.preset ? ref.end || '数据末尾' : '开发段末尾'}）</span>
          <input type="date" value={end} onChange={(e) => setEnd(e.target.value)} />
        </label>
        <label className="field">
          <span>起点</span>
          <label className="check-row">
            <input type="checkbox" checked={sweep} onChange={(e) => setSweep(e.target.checked)} /> 月度多起点扫描
          </label>
        </label>
      </div>
      <p className="subtle-note">
        {row.preset
          ? '原样预设可以复现文档里的已发表区间（该研究族的留出段此前已被使用，结果会标注“复现”）。'
          : '新策略只能用开发段（≤ 2024-12-31）回测；留出段需要先写预登记、每个策略只能解封一次。'}
        同一策略、同一区间只算一次，再点会直接读缓存。
      </p>
      <div className="form-actions">
        <button className="primary" onClick={submit}>
          <Play size={15} /> 提交回测
        </button>
      </div>
      <div className="table-wrap">
        <table>
          <thead>
            <tr>
              <th>区间</th>
              <th>样本窗</th>
              <th>年化</th>
              <th>最大回撤</th>
              <th>Sharpe</th>
              <th>年换手</th>
              <th>年成本</th>
              <th>多起点</th>
              <th>比较</th>
            </tr>
          </thead>
          <tbody>
            {runs.map((r) => {
              const m = r.metrics || {}
              const s = r.sweep?.summary
              return (
                <tr key={r.run_id} className={picked?.run_id === r.run_id ? 'selected-row' : ''} onClick={() => setPicked(r)} style={{ cursor: 'pointer' }}>
                  <td>
                    {r.start} → {r.end}
                    {r.note && <small className="subtext">{r.note}</small>}
                  </td>
                  <td>{(r.windows || []).map((w: string) => WINDOW_NAMES[w] || w).join('、')}</td>
                  <td className={m.cagr > 0 ? 'positive' : 'negative'}>{percent(m.cagr)}</td>
                  <td>{percent(m.max_drawdown)}</td>
                  <td>{m.sharpe == null ? '—' : number(m.sharpe, 2)}</td>
                  <td>{m.turnover_per_year == null ? '—' : number(m.turnover_per_year, 1) + '×'}</td>
                  <td>{percent(m.cost_per_year)}</td>
                  <td>{s ? `${s.runs} 个：中位 ${percent(s.cagr_median)} · 最差回撤 ${percent(s.drawdown_worst)}` : '—'}</td>
                  <td onClick={(e) => e.stopPropagation()}>
                    <a href={`#compare/robustness/${r.run_id}`} className="row-link">
                      稳健性
                    </a>
                  </td>
                </tr>
              )
            })}
            {runs.length === 0 && (
              <tr>
                <td colSpan={9}>还没有回测结果。</td>
              </tr>
            )}
          </tbody>
        </table>
      </div>
      {nav && (
        <section className="chart-section">
          <h3 className="chart-title">
            净值 · {picked?.start} → {picked?.end}（{picked?.fidelity === 'weight' ? '权重级' : '股数级'}，年化口径 {picked?.convention}）
          </h3>
          <Chart x={nav.dates} series={[{ name: '净值', values: nav.nav }]} height={280} />
        </section>
      )}
    </>
  )
}

/* ------------------------------------------------------------------ 今日信号 */
function Signal({ row, fail }: { row: Row; fail: Fail }) {
  const [capital, setCapital] = useState<number>(row.spec.capital || 1000000)
  const [data, setData] = useState<Row | null>(null)
  const [busy, setBusy] = useState(false)
  async function load() {
    setBusy(true)
    try {
      setData(await api<Row>(`/strategies/${row.id}/signal?capital=${capital}`))
    } catch (error) {
      fail(error)
    } finally {
      setBusy(false)
    }
  }
  useEffect(() => {
    void load()
  }, [row.id])
  const total = useMemo(() => (data?.orders || []).reduce((a: number, o: Row) => a + o.value, 0), [data])
  return (
    <>
      <div className="toolbar-row">
        <label className="field inline">
          <span>本金</span>
          <input type="number" step="10000" value={capital} onChange={(e) => setCapital(Number(e.target.value))} />
        </label>
        <button onClick={load} disabled={busy}>
          重新计算
        </button>
        <span className="muted">只读：这里不下单，也不写任何账本</span>
      </div>
      {data && (
        <>
          <div className={'callout ' + (data.stale ? 'warn' : '')}>
            <div>
              数据截至 <b>{data.data_date}</b>
              {data.stale ? `（落后 ${data.sessions_behind} 个工作日）` : '（最新）'}
              {data.note ? `。${data.note}` : ''}
            </div>
          </div>
          {data.orders && (
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>代码</th>
                    <th>目标权重</th>
                    <th>收盘价</th>
                    <th>目标份额（整手）</th>
                    <th>金额</th>
                  </tr>
                </thead>
                <tbody>
                  {data.orders.map((o: Row) => (
                    <tr key={o.code}>
                      <td className="mono">{o.code}</td>
                      <td>{percent(o.weight)}</td>
                      <td>{number(o.price, 3)}</td>
                      <td>{number(o.shares)}</td>
                      <td>{number(o.value, 2)}</td>
                    </tr>
                  ))}
                  <tr>
                    <th>合计</th>
                    <td></td>
                    <td></td>
                    <td>剩余现金 {number(data.cash, 2)}</td>
                    <td>{number(total, 2)}</td>
                  </tr>
                </tbody>
              </table>
            </div>
          )}
          {data.names && data.names.length > 0 && (
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>名次</th>
                    <th>代码</th>
                    <th>名称</th>
                    <th>分数</th>
                  </tr>
                </thead>
                <tbody>
                  {data.names.map((n: Row) => (
                    <tr key={n.code}>
                      <td>{n.rank}</td>
                      <td className="mono">{n.code}</td>
                      <td>{n.name || '—'}</td>
                      <td>{number(n.score, 4)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </>
      )}
    </>
  )
}
