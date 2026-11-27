# PPO 为什么没赚到钱，以及怎么证明它是零

日期：2026-11-28。状态：**综述**，不含新实验；把 2026-09-25 ~ 2026-11-23 散落在 60 多份文档里的负面结果串成一条证据链。
每个数字都给出处（`archive/` = 已关闭研究线）。运行产物 `reports/runs` 已于 2026-11-14 误删，数字只能从报告复核、或切回
`research/supply-pressure` 分支重跑。

---

## 0. 结论

**PPO 没赚到钱，不是因为模型太小、训练不够或运气不好，而是因为它要学的东西在这份数据和这套成本下不存在、或存在但被成本吃掉。**
证明分三层：

1. **模型层**：它没有偏离初始化先验（Spearman 0.9999997），剥掉 β 后与等权不可区分。
2. **收益层**：被当成"策略收益"的水位，来自选池、幸存者偏差与小微盘暴露，不是选股。
3. **信号层**：可用的信号方向与 PPO 的先验相反（反转而非动量），而唯一强的信号（1 日反转）在法定费率下就输给等权；
   转成 20 日的机械版本（E1、E2）两次预登记都没过，此后七个新信息源也没有一个在组合层存活。

能留下的是一条不需要预测的配置规则（CPPI + 四只 ETF），和一套"证明为零"的方法。

## 1. 起点：PPO 线跑了什么（2026-09-25 ~ 10-18）

轻量 PPO、容量/预算矩阵、随机初始化八格、多种子（42/123/2026）、delta actor、trade actor、七方向探索、market summary、
priority rank、timing 系列、counterfactual 两轮、独立 Ridge 基线——**全部关闭**，结论都是"未胜等权"或"无合格候选"
（[ppo_value](ppo_value_20261114.md) §4）。试验账本记为 13 轮（末轮 24 trial）（[trial_ledger](trial_ledger.md)）。

光看"没跑赢"不构成证明：也许只是没调好。下面三层回答"为什么调不好"。

## 2. 模型层：它到底学了什么

| 检验 | 结果 | 出处 |
| --- | --- | --- |
| 先验归因 | 9 月那轮训练后排序与初始化先验 Spearman **+0.9999997**，top-20 **20/20** 重合，12 个 run 全部如此；残差只占先验振幅 **0.01%~0.53%**（设计上限 6.25%） | [prior_attribution](archive/prior_attribution_20261107.md) |
| β 剥离 | PPO vs 等权 α：选择窗 **+17.01% vs +16.82%**，测试窗 **+14.27% vs +14.35%**——不可区分 | [baseline_capm](archive/baseline_capm_20261107.md) |
| 随机初始化 | 训练没有超过同结构的随机模型 | [ppo_value](ppo_value_20261114.md) §2.3 |
| 超额奖励（11-06） | 奖励改为对等权超额：最终 **−2.68%**，原始收益对照 **−1.53%**，参考等权 **+12.83%**；唯一效果是跟踪误差降约 40%（被拉向复制指数） | [implementation_plan](implementation_plan.md)（2026-11-06 晚） |
| 强制满仓（300 万） | 超额 −3.07%（对照 −1.79%）；**把费用 1.91% 加回去，毛额 −0.07%，正好等于复制池子** | 同上（2026-11-06 深夜） |

注意先验归因的含义被谨慎限定过：9 月那轮**结构上改不动**，不能单独当"RL 学不会"的证据
（[prior_attribution](archive/prior_attribution_20261107.md)）；真正的检验是 11 月去掉先验后的超额奖励与满仓两轮——它们买到的也是零。

顺带的结构性发现：100 万本金、30 只可买时，**等权参考自己就持有 28.8% 现金、只买 23.9 只**（整手不可分）。
此前"PPO 现金拖累 3.3%"的归因因此部分作废——那不是策略选择持币（[implementation_plan](implementation_plan.md) 2026-11-06 深夜）。

## 3. 收益层：水位从哪来

| 检验 | 结果 | 出处 |
| --- | --- | --- |
| 零决策的 α 最高 | `buy_hold` α **+17.23%**，加规模因子后反升到 +18.21%——水位来自幸存者与规模暴露 | [baseline_capm](archive/baseline_capm_20261107.md) |
| 等权溢价对表真实指数 | 面板算出 **+7.92pp**，同档真实指数（000905/000982）只有 **+0.59pp**；全市场 1/N 的 +3.99pp 作废（静态选档前视 + 57% 权重在后 2,400 只小微盘） | [equal_weight_crosscheck](archive/equal_weight_crosscheck_20261108.md)、[equal_weight_review](archive/equal_weight_review_20261108.md) |
| 全市场 CAPM | 5,056 只（流通市值 98.50%）；β 配对真实（置换 p=0.000），但 SML 斜率与市场溢价之差 t −0.89 → **无法区分** | [capm_full_market](archive/capm_full_market_20261108.md) |
| 选池 vs 全市场 | 研究池 **+18.4%/年** vs 全市场 **+8.9%/年**；幸存者偏差上界只有 **0.54~0.78pp**，9.5pp 的差大部分无法归因（缺退市股价格） | [survivorship](survivorship_20261114.md) |
| 随机 30 只 | 2019–2024 中位 **+10.62%** vs 反转书 +10.70%——信号贡献 0.08pp | [satellite_decision](archive/satellite_decision_20261108.md) |

所以 PPO 回测里那条好看的曲线，扣掉"选了这个池子"之后几乎不剩什么。

## 4. 信号层：输入里有没有东西

| 步骤 | 结果 | 出处 |
| --- | --- | --- |
| 20 个价格特征 IC（NW lag = 持有期） | 60 日持有 **0/20 显著**（若用 lag-5 会假称 4–5 个）；但 13/20 的 \|IC\| 超过经济门槛 0.0048——**量级够、确认不了**；方向**全部为负**（反转） | [price_feature_ic](archive/price_feature_ic_20261106.md) |
| 先验方向 | `momentum_20` 自身 IC −0.027，而 PPO 的 R1 先验按它**正排**——设计前提与数据相反，不是调参可修 | 同上；[implementation_plan](implementation_plan.md) |
| 1 日反转 | 截面开盘→开盘 `body_ratio` IC −0.0258（t 5.69），14/20 显著；毛 ≈0.139%/日 vs 往返成本 ≈0.31% | [autocorrelation](archive/autocorrelation_20261106.md) |
| 1 日反转回测 | 零成本 +217%~+520%；真实成本 −60%~−80%；**滑点为 0 也只有 +69%，仍低于等权 +108.6%** | [reversal_backtest](archive/reversal_backtest_20261106.md) |
| 持有期算术 | 1 日净 −41.8%/年，20 日 +5.3%；盈亏平衡 IC 0.0310 vs 实测 0.0311——**恰好压线** | [research_direction](archive/research_direction_20261107.md) |
| E1（20 日机械反转，298 只，预登记） | V 净超额 +1.85%（**t 0.42**），full +0.25%（t 0.07）→ 未通过 | [e1_reversal](archive/e1_reversal_20261108.md) |
| E2（只换成 PIT 前 1,800 池，门槛 t ≥ 2.5） | V +1.75%（**t 0.23**），full −7.10%；200 次随机对照里落在中位数之下 → **永久关闭价格特征 alpha 族** | [e2_result](archive/e2_result_20261111.md) |

### 4.1 之后的新信息源（都是预登记、都没过）

| 信息源 | 结果 | 出处 |
| --- | --- | --- |
| 限售解禁 | IC −0.0463（t −2.82），但覆盖仅 4.0%，只能做风控排除 | [unlock_ic](archive/unlock_ic_20261108.md) |
| 剔除解禁（供给侧 S1） | 配对 +1.80pp、t 2.25 < 2.5，关族 | [supply_overlay](archive/supply_overlay_20261108.md) |
| 估值 bp | IC +0.0387（t 2.95），分段 t 1.09 / 6.09 → 风格暴露 | [fundamental_ic](archive/fundamental_ic_20261108.md) |
| 业绩预告 / 业绩报表 | t 0.98 / t 0.24 | [information_sources_result](archive/information_sources_result_20261108.md)、[perf_ic](archive/perf_ic_20261111.md) |
| 龙虎榜 | t 0.83，覆盖 0.80% | [lhb_ic](archive/lhb_ic_20261111.md) |
| 股东户数 | IC −0.0282、t −7.01，**测得很准但量级差 9%** | [gdhs_ic](archive/gdhs_ic_20261111.md) |
| 融资融券 | IC −0.0403、t −4.64，**唯一过 IC 门槛**；组合层 −1.06%、t −0.149（效应在 A 股吃不到的空头腿） | [margin_ic](archive/margin_ic_20261111.md)、[margin_portfolio_result](archive/margin_portfolio_result_20261111.md) |
| 量价全特征审计 | 原报告"0 个过门槛"因 Z-score 价格相除作废（真实 1 日 IC −0.0277 / t −6.75，方向与 1 日反转一致） | [investment_advice_review](investment_advice_review_20261116.md) §3.2 |
| 市场杠杆闸门 | 比率版不通过（守卫拦下受污染的"看起来有信号"版本）；增速版 void，整族关闭 | [market_leverage_result](market_leverage_result_20261114.md)、[market_leverage_growth_result](market_leverage_growth_result_20261114.md) |

## 5. 证明为零的方法（可复用）

1. **先验归因**：训练后与初始化的秩相关、top-K 重合、残差占比。比看收益曲线更快定位"输在哪"。
2. **β 剥离 + 规模因子**：零决策策略的 α 是水位基线；α 加因子后上升 = 偏差，不是本事。
3. **同池同本金同整手的基准**，外加**真实指数对表**和**随机 30 只 / 200 次随机对照**。
4. **预登记 + 有效性守卫**：判据先写死；守卫不过整轮 void。市场杠杆一役中守卫（`corr(r20, Δ代码数)` = +0.952）拦下的正是"看起来有信号"的污染版本（斜率 +0.016、t 1.20），干净版 t −0.08。
5. **Newey-West 的 lag 取持有期**，不用默认 lag-5；做功效算术（IC 0.0048 要约 190 年才能确认）。
6. **样本账本**（V / R / P）：记录每段样本被谁用过。R 已被 9 月训练消耗；P 已被 plan_backtest 4 个起点与一次 topK 冒烟触碰——样本外只剩前向。
7. **试验账本**：66 行判定型试验，累计到第 26 次后冻结；"种子重复"与"搜索规模"分开计（[trial_ledger](trial_ledger.md)）。
8. **同族第二次检验抬门槛**（t ≥ 2.5 且每个窗口各自都过），失败就永久关闭，不设 E3。

## 6. 被推翻过的自己（更正不改写历史）

| 原说法 | 更正 | 出处 |
| --- | --- | --- |
| 价格特征"没有信号" | 量级够、方向一致、确认不了 | [price_feature_ic](archive/price_feature_ic_20261106.md) §3.3 |
| 1 日反转"成败看滑点" | 任何滑点下都输给等权 | [reversal_backtest](archive/reversal_backtest_20261106.md) §4 |
| 等权溢价 +3.99pp | 真实指数 +0.59pp；"σ²/2 方差拖累"解释也被撤回 | [equal_weight_crosscheck](archive/equal_weight_crosscheck_20261108.md) §5 |
| PPO 现金拖累 3.3% 是策略持币 | 部分是整手不可分，等权参考自己也持 28.8% | [implementation_plan](implementation_plan.md) |
| 特征审计 IC +0.0095（t 4.46） | −0.0277（t −6.75），96 行全部作废 | [investment_advice_review](investment_advice_review_20261116.md) §3.2 |
| 方案回测中位 5.27% | 4.43%（把真实暴跌当成丢分红抹平了）；≥7% 起点 19.4% → 3.9% | [plan_backtest](plan_backtest_20261112.md) |
| 选错沪深300载体白丢 0.58pp | 漏记分红造成的假差 | [delivery](delivery_20261116.md) §3.2 |

## 7. 这份证据链的边界

- **样本几乎都已花过**：40 份判定型研究里 36 份在已花窗口上判定，前向检验仅 4/40（[methodology_selfaudit](methodology_selfaudit_20261123.md)）。
  "是零"的准确说法是"在这些样本与成本下无法与零区分"。
- **成本没有用数据建模**：组合回测 0/21 用数据建模成本（多为固定费率）。对负面结论这是保守方向（真实成本只会更高），对 CPPI 的正收益则不是。
- **池子不是 PIT 全市场**：298 只研究池是建库时在册快照，缺退市股价格；E2 用了 PIT 前 1,800，结论未变。
- **只覆盖日频及以上**：分钟线 / IOPV 拿不到（[data_effectiveness](data_effectiveness_20261115.md)），盘中微结构没有测过。
- **运行产物已误删**：模型权重不在了，"模型学到了什么"无法再直接用权重回答。
