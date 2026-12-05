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

