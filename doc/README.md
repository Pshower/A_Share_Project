# 项目文档索引

更新日期：2026-11-28（精简版：每份文档一行；详细摘要见各文档首节，旧版长索引见 Git 历史 `9127adc:doc/README.md`）。

## 从这里开始

| 文档 | 一句话 |
| --- | --- |
| [仓库首页](../README.md) | **一页现状**：在跑什么、怎么跑、账本与影子的状态、已知问题 |
| [conclusions_20261128.md](conclusions_20261128.md) | **一页结论**：什么被证明了、什么被否证了、今天该期待多少 |
| [negative_results_20261128.md](negative_results_20261128.md) | 报告：PPO 为什么没赚到钱，以及怎么证明它是零 |
| [preregistration_template.md](preregistration_template.md) | 新研究的预登记模板（六行标准 + 守卫 + 盈亏平衡成本） |
| [workbench_plan_20261128.md](workbench_plan_20261128.md) | 完整工作台规划与进度：数据展示 / 特征工程 / 投资策略 / 策略比较（P0+P1 已交付） |
| [pipeline.md](../pipeline.md) | 架构、不变量、数据口径、改动边界 |
| [implementation_plan.md](implementation_plan.md) | 逐日施工记录（长；按日期倒序查） |

> 本机 PATH 上的 `python` 是 3.9 且无 pandas，所有命令要用
> `& 'D:\ProgramFiles\Anaconda3\envs\AShareGPU\python.exe' -B -m tools.<...>`。

## 执行层（每天在跑的系统）

| 文档 | 一句话 |
| --- | --- |
| [final_plan_20261109.md](final_plan_20261109.md) | 方案定稿：CPPI 楼层 0.90 / 倍数 6 / 带宽 5%，风险腿 A 股+标普各半，安全腿国债 |
| [cppi_strategy_20261109.md](cppi_strategy_20261109.md) | CPPI 在四段历史窗口的达标回测（高利率环境的结论） |
| [etf_menu_20261110.md](etf_menu_20261110.md) | 落地载体：510300 / 510500 / 513500 / 511010 |
| [plan_orders_20261111.md](plan_orders_20261111.md) | 从目标权重到整手订单 |
| [plan_backtest_20261112.md](plan_backtest_20261112.md) | 真实 ETF 上 129 个起点：日频中位 +4.43%、最差回撤 −8.24% |
| [plan_sensitivity_20261114.md](plan_sensitivity_20261114.md) | 本金与带宽敏感性：保留 5%；披露 P 段已被触碰 |
| [account_ledger_20261111.md](account_ledger_20261111.md) | 账本：成交流水是唯一真相，盘前闸门，`mark` 拒绝过期价 |
| [etf_premium_20261114.md](etf_premium_20261114.md) | 513500 溢价：均值回复，用 p95 熔断而非硬禁买 |
| [backup_20261114.md](backup_20261114.md) | 每日备份：sha256 清单、可写性实测、保留 30 份 |
| [daily_recommendation_20261115.md](daily_recommendation_20261115.md) | 全资产每日建议上线（`tools.daily_ops` 21:30） |
| [daily_recommendation_20261120.md](daily_recommendation_20261120.md) | 逐日建议快照 11-20 |
| [daily_recommendation_20261121.md](daily_recommendation_20261121.md) | 逐日建议快照 11-21（含 513500 溢价 12.68% 提示） |

## 影子运行（只花日历时间）

| 文档 | 一句话 |
| --- | --- |
| [shadow_cadence_20261114.md](shadow_cadence_20261114.md) | E1 影子改 20 日一判；链式净值；第一期判读 2026-12-11 |
| [shadow_variants_20261118.md](shadow_variants_20261118.md) | A/B/C/D 四本冻结权重分册；2026-11-28 停止记录（§7） |
| [shadow_alloc_20261123.md](shadow_alloc_20261123.md) | 配置影子三本（fixed6040 / minvar / cvar）；2026-11-28 停止记录（§5） |

## 研究结论（定了方向的数字）

| 文档 | 一句话 |
| --- | --- |
| [ppo_value_20261114.md](ppo_value_20261114.md) | PPO 线没产出策略，留下方法与"别再试"清单 |
| [feature_audit_20261115.md](feature_audit_20261115.md) | 全特征审计（量价部分因 Z-score 错误作废，见投资建议审查 §3.2） |
| [e1_topk_20261114.md](e1_topk_20261114.md) | topK 不改收益只改风险；每天重判把收益打没 |
| [survivorship_20261114.md](survivorship_20261114.md) | 幸存者偏差只能给上界：0.54~0.78pp；选池差 9.5pp 无法归因 |
| [market_leverage_protocol_20261114.md](market_leverage_protocol_20261114.md) | 市场杠杆闸门预登记 |
| [market_leverage_result_20261114.md](market_leverage_result_20261114.md) | 市场杠杆闸门：不通过，关闭 |
| [market_leverage_growth_protocol_20261114.md](market_leverage_growth_protocol_20261114.md) | 增速形式预登记 |
| [market_leverage_growth_result_20261114.md](market_leverage_growth_result_20261114.md) | 增速形式：守卫定错，void，整族关闭 |
| [unified_strategy_protocol_20261115.md](unified_strategy_protocol_20261115.md) | 统一多资产策略预登记 |
| [unified_strategy_20261115.md](unified_strategy_20261115.md) | 12 条规则 0 条通过；长样本回撤 −10.91% / −13.74% |
| [unified_strategy_final_20261115.md](unified_strategy_final_20261115.md) | 收敛稿：谁进谁不进，毛 6.33% → 净 5.6–6.1%（历史口径） |
| [credit_sleeve_20261115.md](credit_sleeve_20261115.md) | 信用债只值 +0.09pp；久期收益是一次性重定价 |
| [fund_vehicles_20261115.md](fund_vehicles_20261115.md) | 载体差（0.58pp 结论已被更正为漏记分红） |
| [equity_bond_tail_protocol_20261123.md](equity_bond_tail_protocol_20261123.md) | 四腿尾部再检验预登记 |
| [equity_bond_tail_20261123.md](equity_bond_tail_20261123.md) | H1 过、H2 被推翻（优化器 98–99% 持债）、H3 不成立；不改方案 |
| [data_sources_20261114.md](data_sources_20261114.md) | 42 个数据接口实测普查 |
| [data_effectiveness_20261115.md](data_effectiveness_20261115.md) | 数据有效程度评分卡：A 级只有利率与 ETF 价格/分红 |
| [roadmap_20261114.md](roadmap_20261114.md) | alpha 关闭后的四件事：降回撤、减损耗、安全腿、测量可信 |
| [external_research_scan_20261122.md](external_research_scan_20261122.md) | 外部文献扫描（arXiv / OpenAlex） |
| [external_deepread_20261123.md](external_deepread_20261123.md) | 三篇外部文献深读；六行标准原文 |
| [methodology_selfaudit_20261123.md](methodology_selfaudit_20261123.md) | 40 份研究的方法学自审：成本建模 0/21 是最大短板 |
| [trial_ledger.md](trial_ledger.md) | 试验账本：全部判定型试验，只增不改 |

## 审查与运维

| 文档 | 一句话 |
| --- | --- |
| [repository_review_20261115.md](repository_review_20261115.md) | 全仓审查第一、二轮（25 项） |
| [investment_advice_review_20261116.md](investment_advice_review_20261116.md) | 审"建议本身"：13 项，含 Z-score 错误与漏记分红 |
| [repository_review_20261117.md](repository_review_20261117.md) | 代码审查第三轮（18 项） |
| [repository_review_20261119.md](repository_review_20261119.md) | 第四轮：修复验收 |
| [architecture_review_20261120.md](architecture_review_20261120.md) | 架构审查：三根大梁成立；CI 首跑抓到测试依赖本地缓存 |
| [operations_20261119.md](operations_20261119.md) | 运营检查：日历到期、备份调度、原始档案体检 |
| [delivery_20261116.md](delivery_20261116.md) | 交付记录；§4 按起点利率分档的预期收益 |
| [repository_cleanup_20261114.md](repository_cleanup_20261114.md) | 仓库清理记录 |
| [data_inventory.md](data_inventory.md) | 本地数据资产清单 |
| [online_market_runbook.md](online_market_runbook.md) | 联网下载与实时报价手册 |
| [research_workflow.md](research_workflow.md) | 本地复现命令 |
| [opencode_proxy_20261110.md](opencode_proxy_20261110.md) | 本地代理用法 |

## 归档：已关闭研究线的报告

历史证据，代码在 `research/supply-pressure` 分支；正文里的命令是当时的运行记录，现在不可执行。

| 研究线 | 结论 | 文档 |
| --- | --- | --- |
| RL / PPO（2026-09~10） | 未形成合格候选；先验归因 Spearman 0.9999997，剥 β 后与等权不可区分 | [research_record_20261011.md](archive/research_record_20261011.md)、[agent_improvement_protocol_20260927.md](archive/agent_improvement_protocol_20260927.md)、[counterfactual_learning_scheduling_20261017.md](archive/counterfactual_learning_scheduling_20261017.md)、[critic_initialization_probe_20261017.md](archive/critic_initialization_probe_20261017.md)、[prior_attribution_20261107.md](archive/prior_attribution_20261107.md)、[baseline_capm_20261107.md](archive/baseline_capm_20261107.md) |
| 仓位控制 | 波动率缩放未通过，关闭 | [exposure_control_plan_20261105.md](archive/exposure_control_plan_20261105.md)、[exposure_stage1_20261105.md](archive/exposure_stage1_20261105.md)、[exposure_stage2_20261105.md](archive/exposure_stage2_20261105.md)、[alpha_program_20261106.md](archive/alpha_program_20261106.md)、[alpha_measure_20261106.md](archive/alpha_measure_20261106.md) |
| 价格特征 alpha | 1 日反转被成本吃掉；E1 t 0.42、E2 t 0.23，永久关闭 | [signal_expansion_protocol_20261105.md](archive/signal_expansion_protocol_20261105.md)、[signal_expansion_20261105.md](archive/signal_expansion_20261105.md)、[price_feature_ic_20261106.md](archive/price_feature_ic_20261106.md)、[autocorrelation_20261106.md](archive/autocorrelation_20261106.md)、[reversal_backtest_20261106.md](archive/reversal_backtest_20261106.md)、[research_direction_20261107.md](archive/research_direction_20261107.md)、[feature_backtest_20261108.md](archive/feature_backtest_20261108.md)、[selection_diagnostics_20261108.md](archive/selection_diagnostics_20261108.md)、[e1_reversal_20261108.md](archive/e1_reversal_20261108.md)、[e2_protocol_20261108.md](archive/e2_protocol_20261108.md)、[e2_result_20261111.md](archive/e2_result_20261111.md)、[satellite_decision_20261108.md](archive/satellite_decision_20261108.md) |
| 等权 / CAPM | 等权溢价 3.99pp 作废（静态选档前视 + 57% 权重压在小微盘；"σ²/2"解释亦已撤回）；CAPM 斜率与溢价无法区分 | [capm_protocol_20261107.md](archive/capm_protocol_20261107.md)、[capm_full_market_20261108.md](archive/capm_full_market_20261108.md)、[equal_weight_crosscheck_20261108.md](archive/equal_weight_crosscheck_20261108.md)、[equal_weight_review_20261108.md](archive/equal_weight_review_20261108.md)、[tail_exposure_20261108.md](archive/tail_exposure_20261108.md)、[allocation_study_20261108.md](archive/allocation_study_20261108.md) |
| 新信息源 | 解禁覆盖 4%、股东户数量级差 9%、融资融券 IC 过但组合 −1.06%、业绩/龙虎榜/拥挤度不过；供给侧 t 2.25 关闭 | [information_sources_20261108.md](archive/information_sources_20261108.md)、[information_sources_result_20261108.md](archive/information_sources_result_20261108.md)、[unlock_ic_20261108.md](archive/unlock_ic_20261108.md)、[fund_flow_20261108.md](archive/fund_flow_20261108.md)、[fundamental_ic_20261108.md](archive/fundamental_ic_20261108.md)、[lhb_ic_20261111.md](archive/lhb_ic_20261111.md)、[gdhs_ic_20261111.md](archive/gdhs_ic_20261111.md)、[margin_ic_20261111.md](archive/margin_ic_20261111.md)、[margin_portfolio_protocol_20261111.md](archive/margin_portfolio_protocol_20261111.md)、[margin_portfolio_result_20261111.md](archive/margin_portfolio_result_20261111.md)、[perf_ic_20261111.md](archive/perf_ic_20261111.md)、[crowding_overlay_protocol_20261111.md](archive/crowding_overlay_protocol_20261111.md)、[crowding_overlay_result_20261111.md](archive/crowding_overlay_result_20261111.md)、[research_direction_20261108.md](archive/research_direction_20261108.md)、[supply_overlay_20261108.md](archive/supply_overlay_20261108.md) |
| 资产配置到 CPPI | 回撤约束下 7% 依赖安全腿 ≈4% carry；1.6% carry 下 0% 起点达标 | [allocation_robustness_20261108.md](archive/allocation_robustness_20261108.md)、[return_context_20261108.md](archive/return_context_20261108.md)、[dividend_yield_20261108.md](archive/dividend_yield_20261108.md)、[dividend_sleeve_20261108.md](archive/dividend_sleeve_20261108.md)、[dividend_sleeve_crosscheck_20261108.md](archive/dividend_sleeve_crosscheck_20261108.md)、[drawdown_target_20261108.md](archive/drawdown_target_20261108.md)、[global_frontier_20261109.md](archive/global_frontier_20261109.md)、[cppi_gap_risk_20261109.md](archive/cppi_gap_risk_20261109.md)、[cppi_bond_sensitivity_20261109.md](archive/cppi_bond_sensitivity_20261109.md)、[cppi_crisis_20261109.md](archive/cppi_crisis_20261109.md)、[bond_yield_context_20261109.md](archive/bond_yield_context_20261109.md)、[gold_substitution_20261110.md](archive/gold_substitution_20261110.md)、[cppi_start_dates_20261110.md](archive/cppi_start_dates_20261110.md) |
| 工程与设计（旧工作台、数据管线） | 设计与运行手册，代码已移出本分支 | [trading_environment.md](archive/trading_environment.md)、[workbench_runbook.md](archive/workbench_runbook.md)、[experiment_workbench_runbook.md](archive/experiment_workbench_runbook.md)、[frontend_workbench_design.md](archive/frontend_workbench_design.md)、[gpu_environment.md](archive/gpu_environment.md)、[daily_advice_program.md](archive/daily_advice_program.md)、[bulk_download_runbook.md](archive/bulk_download_runbook.md)、[akshare_download_expansion.md](archive/akshare_download_expansion.md)、[training_data_linkage.md](archive/training_data_linkage.md)、[feature_builder_plan.md](archive/feature_builder_plan.md)、[training_data_improvement_plan.md](archive/training_data_improvement_plan.md)、[data_feature_ppo_integration_plan.md](archive/data_feature_ppo_integration_plan.md)、[market_information_indicator_plan.md](archive/market_information_indicator_plan.md)、[eod_allocation_plan.md](archive/eod_allocation_plan.md)、[market_model_prediction_plan.md](archive/market_model_prediction_plan.md)、[online_data_live_decision_plan.md](archive/online_data_live_decision_plan.md)、[market_summary_research_notes_20261007.md](archive/market_summary_research_notes_20261007.md)、[sina_hs300_protocol_20260927.md](archive/sina_hs300_protocol_20260927.md) |
| 仓库审查（旧） | 历次盘点与审查 | [repository_audit_fixes.md](archive/repository_audit_fixes.md)、[repository_inventory_20261108.md](archive/repository_inventory_20261108.md)、[repository_overview_20261108.md](archive/repository_overview_20261108.md)、[repository_review_20261110.md](archive/repository_review_20261110.md) |

## 文档规范

1. **命名**：`主题_YYYYMMDD.md`，日期是写下结论的那天。
2. **结论前置**：第一节必须是「结论」，数字带口径（样本区间、频率、是否含成本）。
3. **更正不改写历史**：在原文顶部加「更正」，写清旧值、新值、原因。
4. **新研究先预登记**：复制[预登记模板](preregistration_template.md)，并在[试验账本](trial_ledger.md)追加一行。
5. **索引只写一句话**：细节放在文档自己的首节，不复制到这里。
6. **检查**：动过文档就跑 `tools.doc_lint`（断链、缺标题、指向已删工具、未入索引）。
