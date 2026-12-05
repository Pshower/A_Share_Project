import { useEffect, useState } from 'react'
import { Activity, ChartColumn, Database, FlaskConical, Target, Wallet } from 'lucide-react'
import ExecutionPage from './ExecutionPage'
import OverviewPage from './OverviewPage'
import { CatalogPage, DownloadPage, HealthPage, InstrumentPage, JobsPage } from './DataPages'
import { CompareRunsPage, DailyForwardPage, RobustnessPage } from './ComparePage'
import { FeatureDiagnosePage, FeatureRecipesPage, FeatureSetsPage, LinearModelsPage } from './FeaturesPage'
import StrategyPage from './StrategyPage'
import { api } from './api'

type Page = { id: string; name: string; hidden?: boolean }
type Group = { id: string; name: string; icon: any; pages: Page[] }

const groups: Group[] = [
  {
    id: 'data',
    name: '数据展示',
    icon: Database,
    pages: [
      { id: 'catalog', name: '标的目录' },
      { id: 'download', name: '数据下载' },
      { id: 'jobs', name: '后台任务' },
      { id: 'health', name: '数据健康' },
      { id: 'instrument', name: '标的详情', hidden: true },
    ],
  },
  {
    id: 'features',
    name: '特征工程',
    icon: FlaskConical,
    pages: [
      { id: 'recipes', name: '特征库' },
      { id: 'sets', name: '特征集' },
      { id: 'diagnose', name: '特征诊断' },
      { id: 'models', name: '线性模型' },
    ],
  },
  { id: 'strategy', name: '投资策略', icon: Target, pages: [{ id: 'list', name: '策略与回测' }] },
  {
    id: 'compare',
    name: '策略比较',
    icon: ChartColumn,
    pages: [
      { id: 'runs', name: '回测与并排比较' },
      { id: 'robustness', name: '稳健性检验' },
      { id: 'daily', name: '每日任务与前向' },
    ],
  },
  {
    id: 'execution',
    name: '执行记录',
    icon: Wallet,
    pages: [
      { id: 'overview', name: '策略总览' },
      { id: 'books', name: '三本账' },
      { id: 'unified', name: '全资产建议' },
      { id: 'recommend', name: '每日推荐' },
      { id: 'shadow', name: '影子记录' },
    ],
  },
]

type Route = { group: Group; page: Page; args: string[] }

function parseRoute(): Route {
  const [groupId, pageId, ...args] = location.hash.replace(/^#/, '').split('/')
  const group = groups.find((g) => g.id === groupId) || groups[0]
  const page = group.pages.find((p) => p.id === pageId) || group.pages[0]
  return { group, page, args }
}

export default function App() {
  const [system, setSystem] = useState<Record<string, any>>({})
  const [error, setError] = useState('')
  const [route, setRoute] = useState(parseRoute)

  useEffect(() => {
    api('/system')
      .then(setSystem)
      .catch((problem) => setError(String(problem?.message || problem)))
  }, [])

  useEffect(() => {
    const change = () => {
      setRoute(parseRoute())
      setError('')
    }
    addEventListener('hashchange', change)
    return () => removeEventListener('hashchange', change)
  }, [])

  const fail = (problem: unknown) => setError(String((problem as Error)?.message || problem))
  const { group, page, args } = route
  const key = location.hash

  let content
  if (group.id === 'data') {
    if (page.id === 'catalog') content = <CatalogPage fail={fail} />
    else if (page.id === 'instrument') content = <InstrumentPage key={key} kind={args[0]} code={args[1]} fail={fail} />
    else if (page.id === 'download') content = <DownloadPage fail={fail} />
    else if (page.id === 'jobs') content = <JobsPage selected={args[0]} fail={fail} />
    else content = <HealthPage fail={fail} />
  } else if (group.id === 'features') {
    if (page.id === 'sets') content = <FeatureSetsPage fail={fail} />
    else if (page.id === 'diagnose') content = <FeatureDiagnosePage selected={args[0]} fail={fail} />
    else if (page.id === 'models') content = <LinearModelsPage selected={args[0]} fail={fail} />
    else content = <FeatureRecipesPage fail={fail} />
  } else if (group.id === 'strategy') content = <StrategyPage selected={args[0]} fail={fail} />
  else if (group.id === 'compare') {
    if (page.id === 'robustness') content = <RobustnessPage selected={args[0]} fail={fail} />
    else if (page.id === 'daily') content = <DailyForwardPage fail={fail} />
    else content = <CompareRunsPage fail={fail} />
  } else if (page.id === 'overview') content = <OverviewPage fail={fail} />
  else content = <ExecutionPage key={page.id} section={page.id} fail={fail} />

  const activePage = page.hidden ? group.pages[0] : page

  return (
    <div className="app">
      <aside className="sidebar">
        <a className="brand" href="#data/catalog">
          <span className="brand-mark">
            <Activity size={23} />
          </span>
          <span>
            A-SHARE <b>LAB</b>
            <small>研究与执行工作台</small>
          </span>
        </a>
        <nav>
          {groups.map((g) => {
            const Icon = g.icon
            return (
              <div key={g.id} className="nav-group">
                <a href={`#${g.id}/${g.pages[0].id}`} className={'nav-parent ' + (g.id === group.id ? 'current' : '')}>
                  <Icon size={18} />
                  <span>{g.name}</span>
                </a>
                <div className="nav-sub">
                  {g.pages
                    .filter((p) => !p.hidden)
                    .map((p) => (
                      <a
                        key={p.id}
                        href={`#${g.id}/${p.id}`}
                        className={g.id === group.id && activePage.id === p.id ? 'active' : ''}
                        aria-current={g.id === group.id && activePage.id === p.id ? 'page' : undefined}
                      >
                        {p.name}
                      </a>
                    ))}
                </div>
              </div>
            )
          })}
        </nav>
        <div className="sidebar-bottom">
          <span className="environment-label">LOCAL ENVIRONMENT</span>
          <strong>{system.environment || 'Python'}</strong>
          <small>只写 data/ · configs/ · 回测结果；不写账本</small>
        </div>
      </aside>
      <div className="workspace">
        <header className="topbar">
          <div className="breadcrumb">
            {group.name} <span>/</span> {page.name}
          </div>
          <div className="connection">{error ? '出错' : '本地'}</div>
        </header>
        {error && (
          <div className="error-banner" onClick={() => setError('')} title="点击关闭">
            {error}
          </div>
        )}
        <main className="content">{content}</main>
      </div>
    </div>
  )
}
