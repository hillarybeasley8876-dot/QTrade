# QTrade 三市场实时量化数据看板（Vercel Serverless）

面向 **A 股主板、港股主板、美股纳斯达克** 只读模拟盘（`LIVE_TRADING_ENABLED=false`）的轻量化实时盯市与盘后复盘看板，基于 Vercel Node.js 22+ Serverless Functions 与原生 ES Modules 构建，零重型前端构建依赖。

## 功能视图

1. **三市场总览**：实时三市场净值卡片、A 股连续净值曲线（对比沪深 300）、盘中 `Exec_v5d` 执行流水、5 只跨资产 T+0 观察池、三市场对冲防护速览及**每日复盘决策横幅**。
2. **A 股 Top-20 & ETF**：支持 4 套连续模拟盘（`5天换2`、`8天换2`、`3万 ETF 进取`、`3万 ETF 稳健`）切换与表头排序，实时对接行情源计算逐股浮盈与当日损益。
3. **港股 Core65 + 7500 对冲**：展示 Top-8 龙头与免印花税 `7500.HK` 反指对冲腿贡献、净 Beta 与恒指/恒科超额。
4. **美股纳指 + 1m 高频审计**：展示现役 `C6_BlendV2 + HF_Struct3 + 财报盾` 实时多空对冲持仓、新旧口径拆分及 Yahoo 7 日 1m 高频证伪对比图。
5. **每日复盘 & 调参决策**：对接 `daily_strategy_review.py` 生成的六维防过拟合门控报告、回撤预算进度条、四级裁决（`HOLD_NO_CHANGE` / `UPGRADE_CANDIDATE_READY` / `PARAM_REVIEW` / `RISK_HALT`）与盲测 OOS 候选审批队列。
6. **OOS 实证 & 云端排程**：汇总三市场严格样本外收益、回撤、Calmar、夏普与自动巡检时间表。

## 安全与访问控制

- **严格只读模拟盘**：`/api/live` 与 `/api/auth` 始终返回 `LIVE_TRADING_ENABLED=false`，无任何下单或券商连接能力。
- **Fail-Closed 双重鉴权**：
  - 应用层使用 `HttpOnly + SameSite=Lax + Secure` 的 **HMAC-SHA256** 签名会话 Cookie（`api/_auth.mjs`），未配置密码或密钥时默认拒绝访问；所有 API 响应附加 `Cache-Control: private, no-store`。
  - 建议在 Vercel 项目设置中同步开启 **Vercel Deployment Protection (SSO)** 作为第一道边界防护。

## 环境变量配置（在 Vercel Project Settings 中注入，严禁写入源码）

| 变量名 | 必填 | 说明 |
| :--- | :---: | :--- |
| `DASHBOARD_USERNAME` | 是 | 看板登录账号 |
| `DASHBOARD_PASSWORD` | 是 | 看板登录密码（SHA-256 常量时间比对） |
| `DASHBOARD_SESSION_SECRET` | 是 | 32 字节以上随机字符串，用于签发 HMAC-SHA256 会话 Cookie |
| `CLOUD_REPO` | 否 | 私有模拟盘账本仓库 `<owner>/<repo>`（留空则回退本地快照 `api/_snapshot.mjs`） |
| `CLOUD_REPO_READ_TOKEN` | 否 | 仅具 `Contents: Read-only` 权限的只读 Token，用于实时拉取私有账本与每日复盘 JSON |

## 同步快照与部署

```bash
# 从本地模拟盘账本与最新每日复盘报告刷新静态回退快照 api/_snapshot.mjs
LIVE_TRADING_ENABLED=false PYTHONPATH="platform/src:platform" \
  python platform/scripts/run_daily_strategy_review.py \
  --session-label full_day --sync-vercel-snapshot

# 使用 Vercel CLI 部署（请先在 Vercel 控制台配置上述环境变量）
cd deploy/vercel_dashboard && vercel --prod
```
