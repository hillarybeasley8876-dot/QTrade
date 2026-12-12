# QTrade 云端每日增量更新、Colab 回测与 Google Cloud 绑定指南

本目录与配套模块支持 **Google Colab + Google Cloud Storage (GCS) / Google Drive 云端持久化目录 (`/MyDrive/qtrade_cloud`)**，无需本地常开即可在云端运行：
1. **每日股票/ETF 数据秒级增量入库**：[daily_market_updater.py](../platform/src/qtrade/research/daily_market_updater.py) + [update_daily_market_data.py](../platform/scripts/update_daily_market_data.py) + GitHub Actions 定时任务模板 [daily_market_update_gcs.yml](../deploy/github-actions/daily_market_update_gcs.yml)（腾讯批量收盘接口 40 次 HTTP 请求约 13 秒同步全部 2,759 只沪深主板股票，自动检测除权派息并重锚后复权因子）。
2. **3 万元小资金纯 ETF 跨资产轮动优化（19-ETF 池）**：[etf_30k_strategy.py](../platform/src/qtrade/research/etf_30k_strategy.py)，支持 v3 防御期双债/黄金满仓复利 + 索提诺路径效率动量 + 5日破位熔断高收益版（`Opt2_Growth_v3_DefCompound`，截至 `2026-12-11` 共 9.6 年净收益 **`+346.64%`**、期末 **`133,991`** 元、年化 **`17.51%`**、夏普 **`0.891`**、最大回撤 **`26.81%`**、15 bps 滑点下仍达 **`+284.68%`**）与严格 `<10%` 回撤门控稳健版（`Opt1_Safe`，净收益 **`+61.58%`**、最大回撤 **`7.02%`**）。
3. **100 万元 Top20「5天一换2只 / 8天一换2只 + 极端踩踏熔断 + 次日开盘冻结单」**：[strategy_optimization.py](../platform/src/qtrade/research/strategy_optimization.py)（v3 `GrandEnsemble` 跨架构融合 + 反波动率信念加权 + 极端流动性踩踏熔断与 V 型即刻回补，截至 `2026-12-11` 共 4.3 年跨牛熊：严格「5天换2只」净收益 **`+228.63%`**、最大回撤 **`20.06%`**、近 2 年 **`+99.25%`**；跨周期「8天换2只」`Alpha36_MultiMem` 净收益 **`+334.16%`**、期末 **`434.16` 万元**、年化 **`40.27%`**、夏普 **`1.492`**、最大回撤 **`22.55%`**）。

## 1. 云端运行与自动持久化架构

### 方式 A：Google Colab + Google Cloud / Google Drive 一键云端工作台
打开云端 Notebook `qtrade_strategy_optimization_gcs.ipynb`：
- 通过环境变量 `GCP_PROJECT_ID` 与 `GCS_BUCKET_NAME` 指定云端存储桶。
- 当配置了已开通计费的 GCS Bucket 时，直接读写 `gs://<YOUR_GCS_BUCKET_NAME>/qtrade_research/`；若未配置或尚未关联结算账户，自动无缝挂载至 Google Drive 云端持久化目录 `/content/drive/MyDrive/qtrade_cloud/gcs_mirror`（SHA-256 清单协议完全一致，关闭 Colab 实例后所有增量 Parquet 数据与冻结单永久保留在云端）。

### 方式 B：GitHub Actions + Google Cloud Storage 全自动日更
仓库提供按需启用的工作流模板 [deploy/github-actions/daily_market_update_gcs.yml](../deploy/github-actions/daily_market_update_gcs.yml)（复制到 `.github/workflows/daily_market_update_gcs.yml` 即可启用，遵循仓库“运行位置显式指定、默认不自动触发外部网络任务”原则），启用后每个交易日 **北京时间 16:45（收盘结算后）** 自动运行：
1. 在 GitHub 仓库 `Settings -> Secrets and variables -> Actions` 配置：
   - Variables: `GCP_PROJECT_ID=<YOUR_GCP_PROJECT_ID>`、`GCS_BUCKET_NAME=<YOUR_GCS_BUCKET_NAME>`
   - Secrets: `GCP_WORKLOAD_IDENTITY_PROVIDER`、`GCP_SERVICE_ACCOUNT`（使用 Google Cloud Workload Identity Federation 免密钥授权，无静态私钥泄露风险）
2. 每次运行仅增量拉取 `last_session` 之后的缺失收盘日线，写回 `gs://<bucket>/qtrade_research/live_panels/`，并自动生成下一交易日开盘冻结计划 `frozen_plans/`。

## 2. 命令行与云端回测复现命令

```bash
# 1) 直连 Google Cloud Storage 增量同步全部 2,759 只主板股票 + 19-ETF 并冻结次日开盘单
LIVE_TRADING_ENABLED=false PYTHONPATH="platform/src:platform" \
  python platform/scripts/update_daily_market_data.py \
  --gcs-bucket <YOUR_GCS_BUCKET_NAME> \
  --gcs-project <YOUR_GCP_PROJECT_ID> \
  --gcs-auth adc

# 2) 全量 4.3 年 100w Top20 + 9.6 年 3w 19-ETF 压力测试、图表与次日冻结单生成
LIVE_TRADING_ENABLED=false PYTHONPATH="platform/src:platform" \
  python platform/scripts/run_full_backtest_diagnostics_and_charts.py \
  --bundle-root runtime/bundle_20261210/qtrade-data \
  --start-date 2020-01-01 \
  --output-dir platform/runtime/opt_backtest

# 3) 每日收盘后自动增量同步并结算四套连续 v3 PAPER 模拟盘账户（生成日报与 T+1 开盘冻结单）
LIVE_TRADING_ENABLED=false PYTHONPATH="platform/src:platform" \
  python platform/scripts/run_daily_v3_paper_accounts.py \
  --bundle-root runtime/bundle_20261210/qtrade-data \
  --output-dir platform/runtime/opt_backtest
```

## 3. 安全红线与已知限制
- 全程强制 `LIVE_TRADING_ENABLED=false`，任何开启实盘的环境变量均会触发 `UnsafeConfiguration` 阻断；所有模拟成交均通过 `TradingService` 风控、OMS、100 股/份整手与 `SellabilityLedger`（T+1）执行。
- 日频次日开盘价成交模型（含固定滑点、最低 5 元佣金、股票万五印花税 / ETF 免印花税、开盘涨跌停封板拒单）属于日频研究近似，不等同于集合竞价逐笔队列回放。
