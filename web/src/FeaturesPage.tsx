import { useEffect, useMemo, useState } from 'react'
import { ArrowRight, Play, Plus, RefreshCw, Save, ShieldAlert, Trash2 } from 'lucide-react'
import { api, number, percent } from './api'
import Chart from './Chart'

type Row = Record<string, any>
type Fail = (error: unknown) => void

function signed(value: unknown, digits = 3) {
  if (typeof value !== 'number' || !Number.isFinite(value)) return '—'
  return (value > 0 ? '+' : '') + value.toFixed(digits)
}

function signedPct(value: unknown, digits = 2) {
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

function heatColor(val: number | null, kind: 'cov' | 'corr') {
  if (val == null || !Number.isFinite(val)) return 'transparent'
  if (kind === 'cov') {
    const a = Math.max(0.05, Math.min(0.45, val * 0.45))
    return `rgba(21, 118, 95, ${a.toFixed(2)})`
  }
  const mag = Math.min(0.55, Math.abs(val) * 0.55)
  return val >= 0 ? `rgba(183, 72, 82, ${mag.toFixed(2)})` : `rgba(21, 118, 95, ${mag.toFixed(2)})`
}

/* ============================================================================
 * 1. 特征库 (#features/recipes)
 * ============================================================================ */
export function FeatureRecipesPage({ fail }: { fail: Fail }) {
  const [catalog, setCatalog] = useState<Row | null>(null)
  const [category, setCategory] = useState<string>('全部')
  const [query, setQuery] = useState<string>('')

  useEffect(() => {
    api<Row>('/features/recipes').then(setCatalog).catch(fail)
  }, [])

  const recipes: Row[] = catalog?.recipes || []
  const transforms: Row[] = catalog?.transforms || []
  const categories = useMemo(
    () => ['全部', ...Array.from(new Set(recipes.map((r) => String(r.category || '其他'))))],
    [recipes],
  )
  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase()
    return recipes.filter((r) => {
      if (category !== '全部' && r.category !== category) return false
      if (!q) return true
      return (
        String(r.kind).toLowerCase().includes(q) ||
        String(r.name).toLowerCase().includes(q) ||
        String(r.formula).toLowerCase().includes(q) ||
        String(r.verdict).toLowerCase().includes(q)
      )
    })
  }, [recipes, category, query])

  return (
    <>
      <div className="page-heading">
        <div>
          <p className="eyebrow">特征工程</p>
          <h1>因果特征库</h1>
          <p>
            所有特征均为白名单安全配方（不执行任意用户代码），严格只用 t 日及之前可得信息；另类数据按公告日或滞后交易日对齐。
          </p>
        </div>
      </div>

      <section className="section">
        <div className="toolbar-row">
          <div className="button-group">
            {categories.map((cat) => (
              <button key={cat} className={category === cat ? 'primary' : ''} onClick={() => setCategory(cat)}>
                {cat}
              </button>
            ))}
          </div>
          <div className="search-box">
            <input
              placeholder="搜索配方、公式或历史结论…"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
            />
          </div>
        </div>

        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>配方</th>
                <th>名称</th>
                <th>类别</th>
                <th>公式</th>
                <th>窗口</th>
                <th>前视</th>
                <th>本仓历史检验结论</th>
              </tr>
            </thead>
            <tbody>
              {filtered.map((r) => (
                <tr key={r.kind}>
                  <td className="mono"><strong>{r.kind}</strong></td>
                  <td>{r.name}</td>
                  <td><span className="badge">{r.category}</span></td>
                  <td className="mono small">{r.formula}</td>
                  <td className="mono small">
                    {r.needs_window ? `${r.min_window}..${r.max_window}（默认 ${r.default_window}）` : '固定'}
                  </td>
                  <td><span className="badge succeeded">否</span></td>
                  <td className="small">{r.verdict}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      <section className="section">
        <div className="section-heading">
          <h2>可用截面变换</h2>
          <span>仅在同一交易日横截面内计算，无跨日泄漏</span>
        </div>
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>变换</th>
                <th>名称</th>
                <th>说明</th>
              </tr>
            </thead>
            <tbody>
              {transforms.map((t) => (
                <tr key={t.id}>
                  <td className="mono"><strong>{t.id}</strong></td>
                  <td>{t.name}</td>
                  <td className="mono small">{t.formula}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </>
  )
}

/* ============================================================================
 * 2. 特征集管理与生成 (#features/sets)
 * ============================================================================ */
export function FeatureSetsPage({ fail }: { fail: Fail }) {
  const [sets, setSets] = useState<Row[]>([])
  const [catalog, setCatalog] = useState<Row | null>(null)
  const [name, setName] = useState('价格+波动精选')
  const [pool, setPool] = useState('research_298')
  const [codesText, setCodesText] = useState('')
  const [start, setStart] = useState('2017-01-03')
  const [end, setEnd] = useState('2024-12-31')
  const [basis, setBasis] = useState('hfq')
  const [items, setItems] = useState<Row[]>([
    { name: 'mom_5', kind: 'momentum', window: 5, transform: 'cs_rank' },
    { name: 'mom_20', kind: 'momentum', window: 20, transform: 'cs_rank' },
    { name: 'ma_gap_20', kind: 'ma_gap', window: 20, transform: 'cs_rank' },
    { name: 'vol_20', kind: 'log_volatility', window: 20, transform: 'cs_rank' },
    { name: 'dd_20', kind: 'drawdown', window: 20, transform: 'cs_rank' },
    { name: 'ret_1d', kind: 'return_1d', window: 1, transform: 'cs_rank' },
  ])
  const [busy, setBusy] = useState(false)

  async function load() {
    try {
      const [s, c] = await Promise.all([api<Row[]>('/features/sets'), api<Row>('/features/recipes')])
      setSets(s)
      setCatalog(c)
    } catch (error) {
      fail(error)
    }
  }

  useEffect(() => {
    void load()
  }, [])

  const recipeList: Row[] = catalog?.recipes || []
  const recipeByKind = useMemo(
    () => Object.fromEntries(recipeList.map((r) => [r.kind, r])),
    [recipeList],
  )

  function updateItem(idx: number, patch: Row) {
    setItems((prev) =>
      prev.map((row, i) => {
        if (i !== idx) return row
        const next = { ...row, ...patch }
        const meta = recipeByKind[next.kind]
        if (patch.kind && meta) {
          next.window = meta.default_window
          next.name = meta.needs_window ? `${next.kind}_${next.window}` : next.kind
        }
        return next
      }),
    )
  }

  function addRow(kind = 'momentum', win = 20, transform = 'none', customName = '') {
    const meta = recipeByKind[kind]
    const w = meta ? (meta.needs_window ? win : 1) : win
    const baseName = customName || (meta?.needs_window ? `${kind}_${w}` : kind)
    let unique = baseName
    let k = 2
    while (items.some((r) => r.name === unique)) {
      unique = `${baseName}_${k++}`
    }
    setItems((prev) => [...prev, { name: unique, kind, window: w, transform }])
  }

  async function saveAndBuild(runBuild: boolean) {
    setBusy(true)
    try {
      const codes = pool === 'custom' ? Array.from(new Set(codesText.match(/\d{6}/g) || [])) : []
      const saved = await api<Row>('/features/sets', {
        method: 'POST',
        body: JSON.stringify({
          spec: { name, pool, codes, start, end, basis, recipes: items },
        }),
      })
      if (runBuild) {
        const job = await api<Row>('/jobs', {
          method: 'POST',
          body: JSON.stringify({
            kind: 'build_features',
            params: { set_id: saved.id },
            label: `生成特征集：${name}`,
          }),
        })
        alert(`特征集已保存并提交后台生成任务（${job.id}）。可在“数据展示 → 后台任务”查看进度，完成后即可诊断与训练模型。`)
      }
      await load()
    } catch (error) {
      fail(error)
    } finally {
      setBusy(false)
    }
  }

  async function triggerBuild(setRow: Row) {
    try {
      const job = await api<Row>('/jobs', {
        method: 'POST',
        body: JSON.stringify({
          kind: 'build_features',
          params: { set_id: setRow.id },
          label: `生成特征集：${setRow.name}`,
        }),
      })
      alert(`已提交后台生成任务（${job.id}）。`)
    } catch (error) {
      fail(error)
    }
  }

  async function removeSet(setRow: Row) {
    if (!confirm(`删除特征集配置「${setRow.name}」？已生成的 parquet 文件不会误删其他数据。`)) return
    try {
      await api(`/features/sets/${setRow.id}/delete`, { method: 'POST' })
      await load()
    } catch (error) {
      fail(error)
    }
  }

  return (
    <>
      <div className="page-heading">
        <div>
          <p className="eyebrow">特征工程</p>
          <h1>特征集与面板生成</h1>
          <p>组合安全配方并保存到 configs/features/，通过任务队列生成标准 parquet 面板（同一规格哈希只建一次）。</p>
        </div>
        <button className="icon-button" aria-label="刷新" onClick={load}>
          <RefreshCw size={18} />
        </button>
      </div>

      <section className="section">
        <div className="section-heading">
          <h2>已有特征集（{sets.length}）</h2>
          <span>内置 research_v3 已就绪，可直接诊断与训练</span>
        </div>
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>名称</th>
                <th>标的池 / 区间</th>
                <th>状态</th>
                <th>规模与覆盖率</th>
                <th>哈希</th>
                <th>操作</th>
              </tr>
            </thead>
            <tbody>
              {sets.map((s) => (
                <tr key={s.id}>
                  <td>
                    <strong>{s.name}</strong>
                    <small className="subtext mono">{s.id}{s.builtin ? ' · 内置' : ''}</small>
                  </td>
                  <td>
                    {s.spec?.pool} · {s.spec?.basis || 'hfq'}
                    <small className="subtext">
                      {s.built ? `${s.built.start} → ${s.built.end}` : `${s.spec?.start} → ${s.spec?.end}`}
                    </small>
                  </td>
                  <td>
                    <span className={'status ' + (s.built ? 'status-done' : 'status-queued')}>
                      {s.built ? '已生成' : '未生成'}
                    </span>
                  </td>
                  <td>
                    {s.built ? (
                      <>
                        {s.built.n_codes} 只 × {s.built.n_features} 特征 · {number(s.built.rows)} 行
                        <small className="subtext">
                          {s.built.coverage != null ? `覆盖率 ${percent(s.built.coverage, 1)} · ` : ''}
                          {(s.built.size_bytes / 1048576).toFixed(1)} MB
                        </small>
                      </>
                    ) : (
                      <span className="muted">{(s.spec?.recipes || []).length} 个配方待生成</span>
                    )}
                  </td>
                  <td className="mono small">{String(s.spec_hash || '').slice(0, 10)}</td>
                  <td>
                    <div className="button-group">
                      {s.built && (
                        <>
                          <a href={`#features/diagnose/${s.id}`} className="row-link">诊断</a>
                          <a href={`#features/models/${s.id}`} className="row-link">训练模型</a>
                        </>
                      )}
                      {!s.builtin && (
                        <>
                          <button onClick={() => triggerBuild(s)}>
                            <Play size={13} /> {s.built ? '重用/检查' : '生成'}
                          </button>
                          <button className="danger" onClick={() => removeSet(s)}>
                            <Trash2 size={13} />
                          </button>
                        </>
                      )}
                    </div>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      <section className="section">
        <div className="section-heading">
          <h2>新建特征集</h2>
          <span>输出格式与统一回测引擎完全兼容</span>
        </div>
        <div className="field-grid three">
          <label className="field">
            <span>特征集名称</span>
            <input value={name} onChange={(e) => setName(e.target.value)} />
          </label>
          <label className="field">
            <span>标的池</span>
            <select value={pool} onChange={(e) => setPool(e.target.value)}>
              {(catalog?.pools || []).map((p: Row) => (
                <option key={p.id} value={p.id}>
                  {p.name}
                </option>
              ))}
            </select>
          </label>
          <label className="field">
            <span>价格口径</span>
            <select value={basis} onChange={(e) => setBasis(e.target.value)}>
              <option value="hfq">前复权（研究标准）</option>
              <option value="unadjusted">不复权</option>
            </select>
          </label>
          <label className="field">
            <span>开始日期</span>
            <input type="date" value={start} onChange={(e) => setStart(e.target.value)} />
          </label>
          <label className="field">
            <span>结束日期</span>
            <input type="date" value={end} onChange={(e) => setEnd(e.target.value)} />
          </label>
        </div>

        {pool === 'custom' && (
          <label className="field">
            <span>自定义股票代码（空格或换行分隔，6 位）</span>
            <textarea
              rows={2}
              value={codesText}
              onChange={(e) => setCodesText(e.target.value)}
              placeholder="例如：000001 600519 601318 000333"
            />
          </label>
        )}

        <div className="toolbar-row">
          <button onClick={() => addRow('momentum', 20, 'cs_rank')}>
            <Plus size={14} /> 加一行配方
          </button>
          <button onClick={() => addRow('margin_growth', 20, 'cs_rank', 'margin_g20')}>
            + PIT 融资增速（20 日）
          </button>
          <button onClick={() => addRow('gdhs_change', 1, 'cs_rank', 'gdhs_chg')}>
            + PIT 股东户数变化
          </button>
        </div>

        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>特征名（ASCII）</th>
                <th>配方</th>
                <th>窗口</th>
                <th>截面变换</th>
                <th style={{ width: 60 }}>删</th>
              </tr>
            </thead>
            <tbody>
              {items.map((row, idx) => {
                const meta = recipeByKind[row.kind]
                return (
                  <tr key={idx}>
                    <td>
                      <input
                        value={row.name}
                        onChange={(e) => updateItem(idx, { name: e.target.value })}
                        className="mono"
                      />
                    </td>
                    <td>
                      <select value={row.kind} onChange={(e) => updateItem(idx, { kind: e.target.value })}>
                        {recipeList.map((r) => (
                          <option key={r.kind} value={r.kind}>
                            {r.kind}（{r.name}）
                          </option>
                        ))}
                      </select>
                    </td>
                    <td>
                      <input
                        type="number"
                        value={row.window}
                        disabled={meta && !meta.needs_window}
                        onChange={(e) => updateItem(idx, { window: Number(e.target.value) })}
                        style={{ width: 90 }}
                      />
                    </td>
                    <td>
                      <select
                        value={row.transform || 'none'}
                        onChange={(e) => updateItem(idx, { transform: e.target.value })}
                      >
                        {(catalog?.transforms || []).map((t: Row) => (
                          <option key={t.id} value={t.id}>
                            {t.name}
                          </option>
                        ))}
                      </select>
                    </td>
                    <td>
                      <button
                        className="danger"
                        onClick={() => setItems((prev) => prev.filter((_, i) => i !== idx))}
                        disabled={items.length <= 1}
                      >
                        <Trash2 size={13} />
                      </button>
                    </td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>

        <div className="form-actions">
          <button onClick={() => saveAndBuild(false)} disabled={busy}>
            <Save size={14} /> 仅保存配置
          </button>
          <button className="primary" onClick={() => saveAndBuild(true)} disabled={busy}>
            <Play size={14} /> 保存并排队生成面板
          </button>
        </div>
      </section>
    </>
  )
}

/* ============================================================================
 * 3. 特征诊断 (#features/diagnose/<dataset>)
 * ============================================================================ */
export function FeatureDiagnosePage({ selected, fail }: { selected?: string; fail: Fail }) {
  const [sets, setSets] = useState<Row[]>([])
  const [dataset, setDataset] = useState<string>(selected || 'research_v3')
  const [horizon, setHorizon] = useState<number>(20)
  const [start, setStart] = useState<string>('2019-01-01')
  const [end, setEnd] = useState<string>('2024-12-31')
  const [result, setResult] = useState<Row | null>(null)
  const [activeFeat, setActiveFeat] = useState<string>('')
  const [busy, setBusy] = useState(false)

  useEffect(() => {
    api<Row[]>('/features/sets')
      .then((list) => {
        const built = list.filter((s) => s.built)
        setSets(built)
        if (!selected && built.length > 0 && !built.some((b) => b.id === dataset)) {
          setDataset(built[0].id)
        }
      })
      .catch(fail)
  }, [])

  useEffect(() => {
    if (selected) setDataset(selected)
  }, [selected])

  async function runDiag() {
    if (!dataset) return
    setBusy(true)
    try {
      const data = await api<Row>('/features/diagnose', {
        method: 'POST',
        body: JSON.stringify({ dataset, horizon, start: start || null, end: end || null }),
      })
      setResult(data)
      if (data.features?.length > 0) setActiveFeat(data.features[0].feature)
    } catch (error) {
      fail(error)
    } finally {
      setBusy(false)
    }
  }

  const chosenRow = useMemo(
    () => (result?.features || []).find((f: Row) => f.feature === activeFeat) || result?.features?.[0] || null,
    [result, activeFeat],
  )

  return (
    <>
      <div className="page-heading">
        <div>
          <p className="eyebrow">特征工程</p>
          <h1>特征诊断（覆盖率 · 分布 · 秩 IC · 10 分位）</h1>
          <p>
            未来收益严格按 <b>T+1 开盘 → T+1+h 开盘</b> 计算，t 值用 Newey-West（lag = 持有期）；默认截断在开发段，每次运行自动记入试验账本。
          </p>
        </div>
      </div>

      <section className="section">
        <div className="toolbar-row">
          <label className="field inline">
            <span>特征集</span>
            <select value={dataset} onChange={(e) => setDataset(e.target.value)} style={{ width: 280 }}>
              {sets.map((s) => (
                <option key={s.id} value={s.id}>
                  {s.name}
                </option>
              ))}
            </select>
          </label>
          <label className="field inline">
            <span>未来收益期限</span>
            <select value={horizon} onChange={(e) => setHorizon(Number(e.target.value))} style={{ width: 110 }}>
              {[1, 5, 10, 20, 60].map((h) => (
                <option key={h} value={h}>
                  {h} 个交易日
                </option>
              ))}
            </select>
          </label>
          <label className="field inline">
            <span>开始</span>
            <input type="date" value={start} onChange={(e) => setStart(e.target.value)} style={{ width: 145 }} />
          </label>
          <label className="field inline">
            <span>结束</span>
            <input type="date" value={end} onChange={(e) => setEnd(e.target.value)} style={{ width: 145 }} />
          </label>
          <button className="primary" onClick={runDiag} disabled={!dataset || busy}>
            <Play size={14} /> {busy ? '诊断中…' : '运行诊断'}
          </button>
        </div>
      </section>

      {result && (
        <>
          <div className="callout">
            <ShieldAlert size={16} />
            <div>
              <strong>已记入试验账本（类别：诊断）：</strong>
              区间 <b>{result.start} → {result.end}</b>（{result.n_dates} 交易日 × {result.n_codes} 只股票），
              样本窗 <b>{(result.windows || []).join('、')}</b>（该开发段累计已被查看/回测{' '}
              <b>{result.window_usage?.dev ?? 0}</b> 次，工作台总计 <b>{result.workbench_trials}</b> 次）。
              {result.note ? ` ${result.note}。` : ''} 口径：{result.return_convention}。
            </div>
          </div>

          <section className="section">
            <div className="section-heading">
              <h2>全部特征秩 IC 与分位汇总（点击行查看单特征图）</h2>
              <span>lag={result.horizon} Newey-West |t| ≥ 2 才达双侧 5% 门槛</span>
            </div>
            <div className="table-wrap" style={{ maxHeight: 360 }}>
              <table>
                <thead>
                  <tr>
                    <th>特征</th>
                    <th>覆盖率</th>
                    <th>均值 / 标准差</th>
                    <th>均值秩 IC</th>
                    <th>IC IR</th>
                    <th>NW t (lag={result.horizon})</th>
                    <th>NW t (lag=5 参照)</th>
                    <th>IC &gt; 0 占比</th>
                    <th>10 组 Q10 − Q1</th>
                  </tr>
                </thead>
                <tbody>
                  {(result.features || []).map((f: Row) => (
                    <tr
                      key={f.feature}
                      className={chosenRow?.feature === f.feature ? 'selected-row' : ''}
                      onClick={() => setActiveFeat(f.feature)}
                      style={{ cursor: 'pointer' }}
                    >
                      <td className="mono"><strong>{f.feature}</strong></td>
                      <td>{percent(f.coverage, 1)}</td>
                      <td className="mono small">
                        {f.mean == null ? '—' : `${f.mean.toFixed(3)} / ${f.std?.toFixed(3)}`}
                      </td>
                      <td className={tone(f.ic_mean)}><strong>{signed(f.ic_mean, 4)}</strong></td>
                      <td>{signed(f.ic_ir, 3)}</td>
                      <td className={Math.abs(f.ic_nw_t || 0) >= 2 ? tone(f.ic_nw_t) : 'muted'}>
                        <strong>{signed(f.ic_nw_t, 2)}</strong>
                      </td>
                      <td className="muted">{signed(f.ic_nw5_t, 2)}</td>
                      <td>{percent(f.ic_pos_rate, 1)}</td>
                      <td className={tone(f.decile_spread)}>{signedPct(f.decile_spread, 2)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>

          {chosenRow && (
            <section className="section">
              <div className="section-heading">
                <h2>单特征详情 · <span className="mono">{chosenRow.feature}</span></h2>
                <span>
                  均值 IC {signed(chosenRow.ic_mean, 4)} · NW t {signed(chosenRow.ic_nw_t, 2)} · 有效日 {chosenRow.n_days}
                </span>
              </div>
              <div className="two-charts">
                <div>
                  <h3 className="chart-title">月度截面秩 IC 与累计 IC</h3>
                  <Chart
                    x={chosenRow.ic_series?.dates || []}
                    series={[
                      { name: '月度均值 IC', values: chosenRow.ic_series?.values || [] },
                      { name: '累计月度 IC', values: chosenRow.ic_series?.cum || [] },
                    ]}
                    height={250}
                  />
                </div>
                <div>
                  <h3 className="chart-title">按特征分 10 组的未来 {result.horizon} 日均值收益（Q1 最低 → Q10 最高）</h3>
                  <Chart
                    x={['Q1', 'Q2', 'Q3', 'Q4', 'Q5', 'Q6', 'Q7', 'Q8', 'Q9', 'Q10']}
                    series={[{ name: `${result.horizon} 日未来收益`, values: chosenRow.deciles || [] }]}
                    percentage
                    kind="bar"
                    height={250}
                  />
                </div>
              </div>
              <div style={{ marginTop: 18 }}>
                <h3 className="chart-title">特征值分布直方图（去 1%/99% 极值）</h3>
                <Chart
                  x={chosenRow.histogram?.bins || []}
                  series={[{ name: '样本频数', values: chosenRow.histogram?.counts || [] }]}
                  kind="bar"
                  height={200}
                />
              </div>
            </section>
          )}

          <section className="section">
            <div className="section-heading">
              <h2>特征间截面秩相关矩阵</h2>
              <span>红正绿负；高相关特征在无正则化线性模型中会产生共线性</span>
            </div>
            <div className="table-wrap" style={{ maxHeight: 420 }}>
              <table className="matrix-table">
                <thead>
                  <tr>
                    <th>特征</th>
                    {(result.correlation?.features || []).map((f: string) => (
                      <th key={f} className="mono small" title={f}>{f.slice(0, 10)}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {(result.correlation?.features || []).map((fname: string, i: number) => (
                    <tr key={fname}>
                      <th className="mono small">{fname}</th>
                      {(result.correlation?.matrix?.[i] || []).map((v: number | null, j: number) => (
                        <td
                          key={j}
                          className="mono small"
                          style={{ background: heatColor(v, 'corr'), textAlign: 'center', padding: '4px 6px' }}
                        >
                          {v == null ? '—' : v.toFixed(2)}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>

          <section className="section">
            <div className="section-heading">
              <h2>覆盖率热力图（特征 × 月份）</h2>
              <span>共 {result.coverage_heatmap?.months?.length || 0} 个月</span>
            </div>
            <div className="table-wrap" style={{ maxHeight: 360 }}>
              <table className="matrix-table">
                <thead>
                  <tr>
                    <th>特征</th>
                    {(result.coverage_heatmap?.months || []).map((m: string) => (
                      <th key={m} className="mono small">{m.slice(2)}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {(result.coverage_heatmap?.features || []).map((fname: string, i: number) => (
                    <tr key={fname}>
                      <th className="mono small">{fname}</th>
                      {(result.coverage_heatmap?.matrix?.[i] || []).map((v: number, j: number) => (
                        <td
                          key={j}
                          title={`${fname} @ ${result.coverage_heatmap.months[j]}: ${(v * 100).toFixed(1)}%`}
                          style={{ background: heatColor(v, 'cov'), textAlign: 'center', padding: '3px 4px', fontSize: 10 }}
                        >
                          {Math.round(v * 100)}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        </>
      )}
    </>
  )
}

/* ============================================================================
 * 4. 线性模型训练（滚动前推 Ridge）(#features/models/<dataset>)
 * ============================================================================ */
export function LinearModelsPage({ selected, fail }: { selected?: string; fail: Fail }) {
  const [sets, setSets] = useState<Row[]>([])
  const [models, setModels] = useState<Row[]>([])
  const [pickedId, setPickedId] = useState<string>('')

  const [name, setName] = useState('Ridge 20日滚动（research_v3）')
  const [dataset, setDataset] = useState<string>(selected || 'research_v3')
  const [horizon, setHorizon] = useState<number>(20)
  const [trainYears, setTrainYears] = useState<number>(2)
  const [retrainMonths, setRetrainMonths] = useState<number>(12)
  const [alpha, setAlpha] = useState<number>(1.0)
  const [busy, setBusy] = useState(false)

  async function loadAll() {
    try {
      const [s, m] = await Promise.all([api<Row[]>('/features/sets'), api<Row[]>('/models')])
      setSets(s.filter((x) => x.built))
      setModels(m)
      if (!pickedId && m.length > 0) setPickedId(m[0].id)
    } catch (error) {
      fail(error)
    }
  }

  useEffect(() => {
    void loadAll()
  }, [])

  useEffect(() => {
    if (selected) setDataset(selected)
  }, [selected])

  async function train() {
    setBusy(true)
    try {
      const created = await api<Row>('/models/train', {
        method: 'POST',
        body: JSON.stringify({
          name,
          dataset,
          horizon,
          train_years: trainYears,
          retrain_months: retrainMonths,
          alpha,
        }),
      })
      await loadAll()
      setPickedId(created.id)
    } catch (error) {
      fail(error)
    } finally {
      setBusy(false)
    }
  }

  async function deleteModel(id: string) {
    if (!confirm('删除这个线性模型？引用它的策略将无法再运行回测。')) return
    try {
      await api(`/models/${id}/delete`, { method: 'POST' })
      if (pickedId === id) setPickedId('')
      await loadAll()
    } catch (error) {
      fail(error)
    }
  }

  async function createStrategyFromModel(model: Row) {
    try {
      const spec = {
        name: `线性模型：${model.name}（top30）`,
        kind: 'selection',
        convention: 'topk',
        note: `由滚动前推 Ridge 模型 ${model.id} 生成分数（h=${model.horizon} 日，训练窗 ${model.train_years} 年，α=${model.alpha}），走统一选股引擎与真实成本`,
        universe: { dataset: model.dataset },
        signal: { type: 'linear', model_id: model.id },
        portfolio: { top_k: 30, buffer: 60 },
        rebalance: { every_sessions: model.horizon },
        trading: {
          fidelity: 'share',
          execution: 'next_open',
          lot: 100,
          commission: 0.0003,
          min_commission: 5.0,
          sell_tax: 0.0005,
          slippage: 0.0005,
        },
        capital: 1000000,
      }
      const saved = await api<Row>('/strategies', {
        method: 'POST',
        body: JSON.stringify({ spec }),
      })
      location.hash = `#strategy/list/${saved.id}`
    } catch (error) {
      fail(error)
    }
  }

  const picked = models.find((m) => m.id === pickedId) || null
  const weightEntries = useMemo(() => {
    if (!picked?.mean_weights) return []
    return Object.entries(picked.mean_weights as Record<string, number>).sort(
      (a, b) => Math.abs(b[1]) - Math.abs(a[1]),
    )
  }, [picked])

  return (
    <>
      <div className="page-heading">
        <div>
          <p className="eyebrow">特征工程</p>
          <h1>线性模型训练（滚动前推 Ridge）</h1>
          <p>
            纯 numpy 岭回归预测未来 h 日收益的截面排名；每期训练与测试之间留 h+2 个交易日防泄漏隔离带。训练好的模型只输出“分数”，进入策略页走同一回测引擎。
          </p>
        </div>
      </div>

      <section className="section">
        <div className="section-heading">
          <h2>新建滚动训练</h2>
          <span>区间自动截断至开发段（≤ 2024-12-31），每次训练自动记入试验账本</span>
        </div>
        <div className="field-grid three">
          <label className="field">
            <span>模型名称</span>
            <input value={name} onChange={(e) => setName(e.target.value)} />
          </label>
          <label className="field">
            <span>特征集</span>
            <select value={dataset} onChange={(e) => setDataset(e.target.value)}>
              {sets.map((s) => (
                <option key={s.id} value={s.id}>
                  {s.name}
                </option>
              ))}
            </select>
          </label>
          <label className="field">
            <span>目标持有期 h</span>
            <select value={horizon} onChange={(e) => setHorizon(Number(e.target.value))}>
              {[1, 5, 10, 20, 60].map((h) => (
                <option key={h} value={h}>
                  {h} 个交易日
                </option>
              ))}
            </select>
          </label>
          <label className="field">
            <span>滚动训练窗（年）</span>
            <input
              type="number"
              min={1}
              max={10}
              value={trainYears}
              onChange={(e) => setTrainYears(Number(e.target.value))}
            />
          </label>
          <label className="field">
            <span>重训频率（月）</span>
            <input
              type="number"
              min={1}
              max={24}
              value={retrainMonths}
              onChange={(e) => setRetrainMonths(Number(e.target.value))}
            />
          </label>
          <label className="field">
            <span>L2 正则强度 α</span>
            <input
              type="number"
              step="any"
              value={alpha}
              onChange={(e) => setAlpha(Number(e.target.value))}
            />
          </label>
        </div>
        <div className="form-actions">
          <button className="primary" onClick={train} disabled={busy || !dataset}>
            <Play size={14} /> {busy ? '训练中…' : '训练滚动线性模型'}
          </button>
        </div>
      </section>

      <section className="section">
        <div className="section-heading">
          <h2>已训练模型（{models.length}）</h2>
          <span>点击查看每期系数与样本外 IC，或一键生成选股策略</span>
        </div>
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>模型</th>
                <th>特征集 / 特征数</th>
                <th>滚动设置</th>
                <th>验证区间（开发段内 OOS）</th>
                <th>OOS 秩 IC</th>
                <th>NW t (lag=h)</th>
                <th>操作</th>
              </tr>
            </thead>
            <tbody>
              {models.map((m) => (
                <tr
                  key={m.id}
                  className={pickedId === m.id ? 'selected-row' : ''}
                  onClick={() => setPickedId(m.id)}
                  style={{ cursor: 'pointer' }}
                >
                  <td>
                    <strong>{m.name}</strong>
                    <small className="subtext mono">{m.id}</small>
                  </td>
                  <td>
                    {m.dataset_label || m.dataset}
                    <small className="subtext">{(m.features || []).length} 个特征</small>
                  </td>
                  <td className="small">
                    h={m.horizon} 日 · 训 {m.train_years} 年 / {m.retrain_months} 月重训 · α={m.alpha}
                  </td>
                  <td className="mono small">
                    {m.oos_start} → {m.oos_end}
                    <small className="subtext">隔离带 {m.gap_sessions} 日</small>
                  </td>
                  <td className={tone(m.oos_ic_mean)}><strong>{signed(m.oos_ic_mean, 4)}</strong></td>
                  <td className={Math.abs(m.oos_ic_nw_t || 0) >= 2 ? tone(m.oos_ic_nw_t) : 'muted'}>
                    {signed(m.oos_ic_nw_t, 2)}
                  </td>
                  <td onClick={(e) => e.stopPropagation()}>
                    <div className="button-group">
                      <button className="primary" onClick={() => createStrategyFromModel(m)}>
                        生成选股策略 <ArrowRight size={13} />
                      </button>
                      <button className="danger" onClick={() => deleteModel(m.id)}>
                        <Trash2 size={13} />
                      </button>
                    </div>
                  </td>
                </tr>
              ))}
              {models.length === 0 && (
                <tr>
                  <td colSpan={7}>还没有训练好的线性模型：在上方点击“训练滚动线性模型”。</td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </section>

      {picked && (
        <section className="section">
          <div className="section-heading">
            <h2>模型详情 · {picked.name}</h2>
            <span>
              <span className="badge sample-in">开发段内滚动前推 · 样本内</span>
            </span>
          </div>
          <div className="two-charts">
            <div>
              <h3 className="chart-title">各期滚动样本外（开发段内）月度秩 IC</h3>
              <Chart
                x={picked.ic_series?.dates || []}
                series={[
                  { name: '月度 OOS IC', values: picked.ic_series?.values || [] },
                  { name: '累计 OOS IC', values: picked.ic_series?.cum || [] },
                ]}
                height={250}
              />
            </div>
            <div>
              <h3 className="chart-title">平均特征系数（正 = 预测高收益，负 = 反转方向）</h3>
              <Chart
                x={weightEntries.map(([k]) => k)}
                series={[{ name: '平均 Ridge 系数', values: weightEntries.map(([, v]) => v) }]}
                kind="bar"
                height={250}
              />
            </div>
          </div>

          <h3 className="chart-title" style={{ marginTop: 18 }}>逐期滚动记录</h3>
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>期次</th>
                  <th>训练区间（已扣除 h+2 隔离）</th>
                  <th>预测区间</th>
                  <th>训练样本数</th>
                  <th>OOS 秩 IC</th>
                  <th>权重最大的 3 个特征</th>
                </tr>
              </thead>
              <tbody>
                {(picked.periods || []).map((p: Row) => {
                  const top3 = Object.entries((p.weights || {}) as Record<string, number>)
                    .sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]))
                    .slice(0, 3)
                    .map(([k, v]) => `${k} (${v >= 0 ? '+' : ''}${v.toFixed(3)})`)
                    .join(' · ')
                  return (
                    <tr key={p.period}>
                      <td>第 {p.period} 期</td>
                      <td className="mono small">{p.train_start} → {p.train_end}</td>
                      <td className="mono small">{p.test_start} → {p.test_end}</td>
                      <td>{number(p.train_obs)}</td>
                      <td className={tone(p.oos_ic)}>{signed(p.oos_ic, 4)}</td>
                      <td className="mono small">{top3}</td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>
        </section>
      )}
    </>
  )
}
