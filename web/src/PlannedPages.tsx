import { useEffect, useState } from 'react'
import { api } from './api'

type Row = Record<string, any>
type Fail = (error: unknown) => void

function Planned({ eyebrow, title, text, phase, items }: Row) {
  return (
    <>
      <div className="page-heading">
        <div>
          <p className="eyebrow">{eyebrow}</p>
          <h1>{title}</h1>
          <p>{text}</p>
        </div>
      </div>
      <div className="callout">
        <div>
          <strong>{phase}</strong>：这一页的完整功能在后续阶段交付。下面是已确定的内容。
        </div>
      </div>
      <section className="section">
        <div className="table-wrap">
          <table>
            <tbody>
              {items.map(([name, desc]: [string, string]) => (
                <tr key={name}>
                  <th>{name}</th>
                  <td>{desc}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </>
  )
}

export function FeaturesPage({ fail }: { fail: Fail }) {
  const [recipes, setRecipes] = useState<Row[]>([])
  useEffect(() => {
    api<Row[]>('/features/recipes').then(setRecipes).catch(fail)
  }, [])
  return (
    <>
      <Planned
        eyebrow="特征工程"
        title="特征整理与生成"
        text="用安全配方（不执行任意代码）组合特征集，在选定标的池上生成面板，并查看覆盖率、分布与预测力。"
        phase="P5"
        items={[
          ['特征库', '所有配方的公式、窗口范围、因果性说明，以及本仓当年的检验结论'],
          ['特征集', '组合配方 → 保存为 configs/features/<名字>.json（带版本与哈希）→ 后台任务生成面板'],
          ['特征诊断', '覆盖率、分布、相关矩阵、与未来收益的秩 IC（Newey-West，lag 取持有期）；默认只在 V 段计算，每次查看自动记入试验账本'],
        ]}
      />
      <section className="section">
        <div className="section-heading">
          <h2>现有配方（{recipes.length}）</h2>
          <span>src/data/feature_definitions.py</span>
        </div>
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>配方</th>
                <th>名称</th>
                <th>公式</th>
              </tr>
            </thead>
            <tbody>
              {recipes.map((row) => (
                <tr key={row.kind}>
                  <td className="mono">{row.kind}</td>
                  <td>{row.name}</td>
                  <td className="mono small">{row.formula}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </>
  )
}

export function StrategyPage() {
  return (
    <Planned
      eyebrow="投资策略"
      title="策略定义与交易规则"
      text="每个策略是一份声明式规格：标的池、信号（规则 / 线性模型）、组合构造、调仓节奏、交易规则（成交价、整手、T+1、佣金、印花税、滑点、涨跌停与停牌）、风控叠加。"
      phase="P2–P3"
      items={[
        ['预设策略', 'CPPI 四腿（现行）、固定 60/40、最小方差 / CVaR、E1 反转 top30（含 A/B/C/D）、同池等权、沪深300 买入持有、随机 30 只'],
        ['模型类型', '规则打分与线性模型（本期）；机器学习与强化学习留作后续'],
        ['统一回测引擎', '所有策略共用一套撮合与成本；上线前必须逐位复现现有结论（CPPI 129 起点中位 4.43%、最差 −8.24% 等）'],
        ['今日信号', '任一策略在最新数据上的目标持仓与整手订单（只读）；现在的“全资产建议”见“执行记录”'],
      ]}
    />
  )
}

export function ComparePage() {
  return (
    <Planned
      eyebrow="策略比较"
      title="回测与每日任务结果"
      text="并排比较多次回测（同口径指标、净值、回撤、换手、成本、盈亏平衡成本、样本窗标签），以及每日任务的前向结果。"
      phase="P4"
      items={[
        ['回测登记', '每次回测一条记录：规格哈希、数据哈希、区间、成本、触碰的样本窗'],
        ['并排比较', '年化、波动、Sharpe、最大回撤、换手、成本拖累、相对基准超额与 NW t、盈亏平衡成本、多起点分布'],
        ['稳健性', '起点扫描、成本 0.5× / 1× / 2×、按利率档分组'],
        ['每日任务', '现在可在“执行记录 → 策略总览”查看 paper 账、E1 影子与计划任务运行状态'],
      ]}
    />
  )
}
