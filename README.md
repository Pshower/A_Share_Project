# A 股个人资产配置：执行系统 + 研究档案

一句话：一条**只出信号、不下单**的 CPPI 四腿 ETF 配置系统（每天收盘后算目标权重与整手订单，记三本账），
外加一份完整的负面研究档案（PPO、价格特征、七个信息源都没过预登记门槛）。

- 结论（一页）：[doc/conclusions_20261128.md](doc/conclusions_20261128.md)
- 负面结果报告：[doc/negative_results_20261128.md](doc/negative_results_20261128.md)
- 架构与不变量：[pipeline.md](pipeline.md)　文档索引：[doc/README.md](doc/README.md)

## 现状（2026-11-28）

> **⚠ 自动任务自 2026-11-20 后没有再运行。** 最后一次 `daily_ops` 记录是 `reports/runs/daily_ops/2026-11-20.json`，
> E1 影子与四本分册最后一行都是 11-20，仓库内最后一次自动写入是 11-21（周六）资金流归档。
> 11-23 ~ 11-27 五个交易日没有任何记录。任务不在 Windows 任务计划程序里（`Get-ScheduledTask` 无相关项），
> 而是外部代理调度器里的 `schedule-…` 条目（如 `schedule-2a25684d` 20:00 S2），需要在那个调度器里确认。
> E1 影子主书的第一期判读约在 **2026-12-08**（入场后第 20 个交易日），断档会直接影响它。

| 账本 / 任务 | 状态 | 下一个节点 |
| --- | --- | --- |
| paper（模型自动落账） | 11-20 净值 962,315.83，回撤 −3.77% | 恢复 21:30 每日链 |
| live（真实账户，只出建议） | 1,000,000 现金，**未建仓**，0 笔成交 | 由你决定是否建仓；成交手工录入 |
| backtest | 封口件（`sealed`），只能重跑导出 | — |
| E1 影子主书 | 20 日一判，11-16 入场 | 约 2026-12-08 第一期判读（链式净值 − 同池等权 > 0，否则关闭） |
| 四变体 A/B/C/D | 11-18 开账 | ≥60 个交易日，约 2027-02 中旬 |
| 配置影子 fixed6040 / minvar / cvar | 11-20 收盘开立 | 252 个交易日，约 2027-11 下旬 |
| 交易日历 | 数据源只到 2026-12-31 | 年底前需要新日历，否则每日链会 raise |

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
& $py -B -m tools.daily_ops                     # 每日链（21:30），只出信号
& $py -B -m tools.backup --verify               # 备份核验
& $py -B -m tools.doc_lint                      # 文档自检
cd web; npm run build; cd ..; & $py -B -m src.web.serve   # 只读工作台 http://127.0.0.1:8765
```

## 预期（不要当承诺）

- 真实 ETF 129 个起点：日频中位 +4.43%、最差回撤 −8.24%；**今天的利率档（10y ≈ 1.6%）同档中位只有 0.67% / 1.24%**，
  作者的稳态判断 2–4%。"回撤 ≤10%"只在日频、2016–2026 成立。详见[一页结论](doc/conclusions_20261128.md)。

## 已知问题

1. 自动任务断档（见上）。
2. 远端仓库是**公开**的，11-20 的推送把三本执行账与影子账一并公开了（[架构审查](doc/architecture_review_20261120.md) §7 第 5 条）；是否改私有由你决定。
3. 样本外只剩前向：R 段被 9 月训练消耗，P 段（2026-07 起）已被触碰。
4. `data/`（约 8 GB）不入 Git，只有不可重算的账本与影子记录在 Git 和每日备份里。

## 新研究怎么开

复制 [doc/preregistration_template.md](doc/preregistration_template.md)，在 [doc/trial_ledger.md](doc/trial_ledger.md) 追加一行，提交后再运行。
