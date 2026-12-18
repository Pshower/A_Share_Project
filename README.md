# A 股个人资产配置：执行系统 + 研究档案

一句话：一条**只出信号、不下单**的 CPPI 四腿 ETF 配置系统（每天收盘后算目标权重与整手订单，记三本账），
外加一份完整的负面研究档案（PPO、价格特征、七个信息源都没过预登记门槛）。

- 结论（一页）：[doc/conclusions_20261128.md](doc/conclusions_20261128.md)
- 负面结果报告：[doc/negative_results_20261128.md](doc/negative_results_20261128.md)
- 现行研究计划：[doc/research_plan_20261214.md](doc/research_plan_20261214.md)
- 架构与不变量：[pipeline.md](pipeline.md)　文档索引：[doc/README.md](doc/README.md)

## 现状（2026-12-13）

> **调度已改为 Windows 任务计划程序的固定命令，模型不再触发任何写账本的任务**（`ops/register_tasks.ps1`、`ops/run_job.ps1`）。
> 起因：原先由外部代理调度器（`schedule-…` 条目）提示模型执行，2026-11-20 之后静默停摆，11-23 ~ 11-27 五个交易日没有任何记录。
> **原代理调度器里的旧条目须手动停用**，否则会有两个执行者写同一本账。

| 账本 / 任务 | 状态 | 下一个节点 |
| --- | --- | --- |
| paper（模型自动落账） | 12-11 净值 975,224.11，累计 −2.48%，回撤 −2.48%（最差 −3.77%） | `AShare-Daily` 交易日 21:30 |
| live | **不建仓**（用户决定，2026-11-28）；1,000,000 现金，不再每日出建议 | 需要时手动 `daily_ops --accounts live,paper` |
| backtest | 封口件（`sealed`），只能重跑导出 | — |
| E1 影子主书 | **2026-12-11 第一期未通过并已关闭**（链式 −2.90% vs 同池等权 −0.22%，差 −2.68pp；[判读](doc/shadow_cadence_20261114.md)） | `AShare-E1Shadow` 已于 12-12 到期，不再续期 |
| 四变体 A/B/C/D | **2026-11-28 停止记录**（截止 11-20） | 规则冻结，可按原规则一次性重算（[追记](doc/shadow_variants_20261118.md)） |
| 配置影子 fixed6040 / minvar / cvar | **2026-11-28 停止记录**（只有开立行） | 同上（[追记](doc/shadow_alloc_20261123.md)） |
| 备份 | `AShare-Backup` 交易日 22:00 | — |
| 周六资金流归档 | 2026-11-28 停止 | — |
| 交易日历 | 数据源截至 2026-12-31（12-13 复测） | 年底前自动重试，12-28 周复查，否则每日链会 raise |

运行记录：`logs/jobs/<任务>/<日期>.log`；失败时弹 Windows 通知并追加 `logs/jobs/FAILED.txt`；`logs/jobs/history.tsv` 每次运行一行。

## 核心：个人配置器（11 个模块，边界由测试钉死）

| 模块 | 职责 |
| --- | --- |
| `tools/daily_ops.py` | **唯一每日入口**（21:30）：刷新行情 → 分红同步 → mark → 预检 → 落账 → 曲线；任一步失败整体失败（退出码 2） |
| `tools/plan_orders.py` | CPPI 规则：楼层 0.90、倍数 6、带宽 5%；风险腿 510300/510500 各 25%、513500 50%，安全腿 511010；整手订单 |
| `tools/account_ledger.py` | 账本：成交流水是唯一真相（`replay`），盘前闸门，`mark` 拒绝过期价 |
| `tools/daily_allocation.py` | 全资产建议与落账；live 永不写入 |
| `tools/trading_calendar.py`、`fund_vehicles.py`、`asset_panel.py`、`rates.py`、`etf_premium.py`、`data_health.py` | 日历、载体价格与分红、利率曲线、QDII 溢价熔断（只标注）、原始档案体检 |
| `tools/backup.py` | 不可重算产物打包 + sha256 清单 + `--verify` |

[tests/test_core_boundary.py](tests/test_core_boundary.py) 断言这 11 个模块**只互相引用**，不碰研究工具与 `src/`。
其余 `tools/` 模块属于影子层（`shadow_*`、`forward_panel`、`e1_rule`）或研究复算（`plan_backtest`、`unified_plan`、`e1_topk` 等），
可以在不影响每日链的前提下移走或删除。

## 快速开始

```powershell
$py = 'D:\ProgramFiles\Anaconda3\envs\AShareGPU\python.exe'   # PATH 上的 python 是 3.9、无 pandas

& $py -B -m pytest -q -p no:cacheprovider       # 全离线；写真实账本或联网的测试直接失败
& $py -B -m tools.daily_ops --accounts paper    # 每日链（计划任务 21:30 跑的就是这条），只出信号
& $py -B -m tools.backup --verify               # 备份核验
& $py -B -m tools.doc_lint                      # 文档自检
cd web; npm run build; cd ..; & $py -B -m src.web.serve   # 工作台 http://127.0.0.1:8765 ：数据展示 / 特征工程 / 投资策略 / 策略比较 / 执行记录（P0–P5 已交付）

# 固定任务：注册 / 查看 / 移除（不需要管理员，按当前用户、登录时运行）
powershell -NoProfile -ExecutionPolicy Bypass -File ops\register_tasks.ps1
powershell -NoProfile -ExecutionPolicy Bypass -File ops\register_tasks.ps1 -List
powershell -NoProfile -ExecutionPolicy Bypass -File ops\run_job.ps1 -Job daily   # 手动跑一次
```

## 预期（不要当承诺）

- 真实 ETF 129 个起点：日频中位 +4.43%、最差回撤 −8.24%；**今天的利率档（10y ≈ 1.6%）同档中位只有 0.67% / 1.24%**，
  作者的稳态判断 2–4%。"回撤 ≤10%"只在日频、2016–2026 成立。详见[一页结论](doc/conclusions_20261128.md)。

## 已知问题

1. 原代理调度器的旧条目须手动停用（见上）。计划任务只在登录时运行；电脑关机或睡眠错过的时点不补跑。
2. 远端仓库是**公开**的，11-20 的推送把三本执行账与影子账一并公开了（[架构审查](doc/archive/architecture_review_20261120.md) §7 第 5 条）；是否改私有由你决定。
3. 样本外只剩前向：R 段被 9 月训练消耗，P 段（2026-07 起）已被触碰。
4. `data/`（约 8 GB）不入 Git，只有不可重算的账本与影子记录在 Git 和每日备份里。

## 新研究怎么开

复制 [doc/preregistration_template.md](doc/preregistration_template.md)，在 [doc/trial_ledger.md](doc/trial_ledger.md) 追加一行，提交后再运行。
