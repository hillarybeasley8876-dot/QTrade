# 架构决策

## 2026-12-10 统一维护源码、分别管理账户状态

QTrade 主仓按通用平台、个人平台、研究和展示四个目录维护。两个同名 Python 包分别安装，避免改变冻结策略的依赖解析。调整调仓频率的实验和 ETF 前瞻账户分别保存输入与结果。原生账本继续绑定其冻结的源码和输入指纹，公开源码更新与运行账户切换分别验收。

公开门户将已结算的账户收益与研究执行分开。三个模拟账户共用一个看板，个人研究在服务端读取固定来源，访客无需原生账户密码。压力测试仅重估既有持仓。冻结重放沿用原服务的执行状态和任务归属。

## 独立源码快照

在一个源码仓中保留通用平台和个人研究两套包、依赖和运行入口。使用独立环境和运行目录，保留个人账户与通用账户的进程、会话和账本隔离。

## 显式运行位置

发布读取、研究排队、看板代理及行情、模型、账本输入由操作者指定。发布传输沿用固定目标与校验机制。应用保留经过检查的历史研究合同，历史证据由独立存储提供。

## 模拟执行

组合、风控、OMS、执行和模拟网关顺序保持。恢复须经人工授权和成功对账。公开快照默认关闭实盘和外部订单传输。

## 每日增量行情同步、跨设备行情包拼接、3w 19-ETF 跨资产轮动与 Google Cloud 存储

新增 `bundle_loader.py`、`external_data_enrichment.py`、`daily_market_updater.py`、`etf_30k_strategy.py`、`strategy_optimization.py`、`daily_v3_paper_runner.py` 与 `gcs_object_store.py`：
- **外部多维时点数据增强、`Alpha48` 微观/特质因子、长短双记忆 Huber/L2 集成与因果分数平滑**：采集申万历史时点行业分类（严格按 `start_date <= session` 对齐）、31 个申万一级行业官方日线（增量合并防回退）、中美国债收益率曲线（美债滞后 1 个交易日对齐上海收盘）及 19-ETF 大小盘/红利成长利差；在 `Alpha36` 基础上扩展特质波动率 `idio_vol20`、60 日行业动量持续性 `ind_mom60`、VWAP 尾盘吸筹 `vwap_close_drift10` 等 12 项因子组成 `Alpha48`；融合长记忆平权 L2 与自适应 `HL=500` Huber/L2 近期记忆（`multi_memory_blend_weight=0.45`），并对日度打分施加因果时间序列 EMA（`score_ema_span=5`）消除单日反转抖动。
- **跨设备行情开发包双源拼接与实时增量延伸（`20261210.rar` + `live_extension_df`）**：按产品分别读取 `formal/daily`（截至 `2026-11-20`）与 `shared/daily`（截至 `2026-12-10`），核验重叠期后复权连续性并支持无缝拼接 `2026-12-10` 之后的云端增量收盘日线（`live_extension_df`），显式分离信号复权口径（`hfq_*`）与 100 股整手执行口径（`raw_*` 及交易所 `limit_up`/`limit_down`）。
- **批量秒级增量数据收集与云端持久化存储**：`daily_market_updater.py` 支持腾讯批量收盘快照（`fetch_tencent_batch_close_quotes`，70 只/批，约 13 秒同步全部 2,759 只主板股票当日收盘、真实人民币成交额、涨跌停价与 `last_raw_close / preclose` 自动除权后复权因子重锚），禁止盘中未收盘残缺数据入库；云端工作台通过环境变量（`GCP_PROJECT_ID` / `GCS_BUCKET_NAME`）直连 Google Cloud Storage，并在未配置计费 Bucket 时自动无缝回退至 Google Drive 云端持久化目录 `/MyDrive/qtrade_cloud/`。
- **最高收益默认模拟策略、极端踩踏熔断与连续四账户 PAPER 每日结算**：全量 2,759 只主板 Top20 提供原版「每 5 个交易日最多替换 2 只（`GrandEnsemble_EMA4` 跨架构融合 + `inv_vol_conviction` 反波动率信念加权 + 因果极端流动性踩踏熔断 `waterfall_breadth_threshold=0.16` 与 V 型反转即刻回补）」及跨周期最高收益「每 8 个交易日最多替换 2 只（`Alpha36_MultiMem` + 踩踏熔断）」双冠军轨道；3 万元 19-ETF 同时提供防御期双债/黄金满仓复利 + 索提诺路径效率动量 + 5 日破位熔断高收益版（`Opt2_Growth_v3_DefCompound`，25 交易日复核）与 `<10%` 回撤门控稳健版（`Opt1_Safe`）。`daily_v3_paper_runner.py` 为四套独立 PAPER 账户维护持久化账本、幂等交易日结算与历史净值/成交连续性对账（对账失配即进入 `HALTED_RECONCILIATION_REQUIRED` 熔断），所有模拟成交严格经由 `TradingService` 与 `SellabilityLedger`（T+1）执行，`LIVE_TRADING_ENABLED=false` 保持不变。

## 2026-12-14～12-16 跨市场策略引擎（美股 / 港股）、高频微结构证伪与每日防过拟合复盘治理

新增 `minute_bar_pipeline.py`、`deep_alpha_models.py`、`intraday_live_tracker.py`、`us_quant_engine.py`、`hk_quant_engine.py` 与 `daily_strategy_review.py`（双工作树镜像至 `personal/`）：
- **美股纳斯达克严格 T-1 多因子 + 10% 高频微结构 + 财报避雷盾（`us_quant_engine.py`）**：
  - 证伪纯日内 T+0 强平高频（Yahoo 7 日 92,808 根 1m K 线与 2 年 1h 回测显示纯日内策略全为负收益），保留分钟线用于 `09:30–10:30 EST` `1m_vwap_antigap` 防跳空执行与日频微结构因子 `HF_Struct3`（`+hf_upside_rv_ratio`、`+hf2_open_to_vwap`、`-hf2_pm_minus_am_ret`）。
  - 采用 `90% C6_BlendV2 + 10% HF_Struct3`（Alpaca 5m 环境变量主源 + Yahoo 5m 零 Key 备源 + 优雅降级纯 C6）并叠加免 Key Nasdaq Earnings Calendar `[T, T+1]` 财报避雷盾（等比缩放 QQQ 空头对冲腿，不误伤滞后换仓持仓状态）；淘汰在恐慌底部踏空的 VIX/HYG 二次硬减仓规则。
- **港股主板真实双向 0.10% 印花税约束下的结构设计（`hk_quant_engine.py`）**：
  - 针对港股正股双向 `0.10%` 印花税（双边总摩擦 `33 bps`）导致高频调仓与正股微结构因子（`HF_Struct3`）在盲测 OOS 失效的结构特征，固定 `65%` 低换手 Top-8 龙头核心（减少印花税损耗），将全部宏观择时、南向资金 5 日净流出增强（`+8%`，免 Key 东方财富源）与熊市对冲集中于 **100% 免印花税的 ETF 层（`7500.HK` / `2840.HK`）**，且保持全现金零融券约束。
- **每日收盘六维防过拟合复盘与四级调参治理（`daily_strategy_review.py`）**：
  - 严格禁止依据单日盈亏噪音自动修改策略参数；通过账本对账、OOS 回撤预算、≥10 日最低统计样本窗、滚动超额衰减、费率磨损、防御对冲有效性与盲测 OOS 候选审批队列六项门控输出 `HOLD_NO_CHANGE` / `UPGRADE_CANDIDATE_READY` / `PARAM_REVIEW` / `RISK_HALT` 四级裁决。
- **三市场只读实时量化数据看板（`deploy/vercel_dashboard/`）**：
  - 采用 Vercel Serverless Functions（`api/auth.mjs` / `api/live.mjs`）+ 静态前端提供零构建三市场实时盯市与每日复盘可视化；所有访问账号、密码、Cookie 签名密钥及可选私有账本仓库均通过运行时环境变量注入，默认 fail-closed 且强制 `LIVE_TRADING_ENABLED=false`。
- **安全与已知限制**：所有策略引擎与回测脚本均强制校验 `LIVE_TRADING_ENABLED=false`，外部只读数据 Key（如 Alpaca）仅通过环境变量注入、严禁硬编码入库；当前美股 30 龙头池在早期历史段存在一定现代市值选股幸存者偏差（已在治理队列中登记无幸存者偏差的 `U100 v2` 候选方案供后续实盘赛马与审批）。
