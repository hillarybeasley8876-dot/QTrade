# QTrade · A 股与 ETF 量化研究及模拟交易

QTrade 集中维护通用交易平台、个人股票策略、ETF 研究和模拟账户看板。第一次接手可从下表找到策略，再按[运行逻辑](docs/platform.md)追到行情、执行和账本。

[打开模拟交易看板](https://protection-jpg-formula-connectivity.trycloudflare.com/dashboards/) · [个人工作台与网关](deploy/viewer-gateway/README.md) · [当前状态](CURRENT_STATE.md)。看板读取运行服务，临时隧道重启后地址可能变化。

## 账户和研究项目

| 项目 | 负责什么 | 源码入口 |
| --- | --- | --- |
| Top20 股票模拟账户 | 本金 100 万元，每 5 个交易会话复核，单次最多替换 2 只。其余会话更新持仓估值 | [日线执行](platform/src/qtrade/research/daily_top20_paper.py) |
| 个人 P4 股票模拟账户 | 本金 3 万元，按 P4 冻结意图、可用现金和持仓约束独立结算 | [P4 每日执行](personal/src/qtrade/research/personal_p4_daily.py) |
| 个人 P3/C0 股票模拟账户 | 本金 3 万元，单独核对持仓权益。11 月 23 日 SH603167 权益待对账，阻塞只归本账户 | [P3 每日执行](personal/src/qtrade/research/personal_p3_daily.py) |
| Top20 调仓频率研究 | 用相同七个会话比较检查间隔与替换上限，含每日检查、最多换三只的实验 | [回放和评分](research/top20-cadence/) |
| 个人 3 万元四席股票研究 | 将 Top20 评分用于四席现金约束组合，比较因子、整手可买性、实际成交及费用后收益 | [评分、回放与归因](research/personal-top20-30k-20261208/) |
| 个人收益研究 | 比较排序、持仓分配、市场暴露、调仓频率与公司行动对收益的影响 | [研究流程](research/personal-profit-research-20261208/) · [β 对照](personal/scripts/personal_profit_program/beta/) |
| 个人 ETF 研究及前瞻模拟 | 从 19 只 ETF 的研究池比较轮动策略，C03、C07 分账户跟踪各自的 60 会话前瞻计划 | [ETF 研究与模拟](research/personal-etf-research-20261208/) |

## 基础组件

| 开发位置 | 职责 |
| --- | --- |
| [通用平台](platform/README.md) | 提供[数据管理](platform/src/qtrade/data/)、[行情接口](platform/src/qtrade/market_data/)、研究与回测、模拟执行和通用工作台 |
| [组合](platform/src/qtrade/portfolio/) → [风控](platform/src/qtrade/risk/) → [OMS](platform/src/qtrade/oms/) → [执行](platform/src/qtrade/execution/) → [网关适配器](platform/src/qtrade/adapters/) | 组合产生交易意图，风控审核风险，OMS 跟踪订单，执行层调用网关 |
| [会计](platform/src/qtrade/accounting/) · [对账](platform/src/qtrade/reconciliation/) · [恢复](platform/src/qtrade/recovery/) | 记录现金、持仓、费用与净值，校验账户一致性。停机恢复需要人工操作并成功对账 |
| [个人平台](personal/README.md) | 保留个人策略依赖、独立账本、运行入口及前端 |
| [研究目录](research/README.md) | 存放跨账户对照、候选模型、历史回放与独立 ETF 前瞻跟踪 |
| [看板网关](deploy/viewer-gateway/README.md) | 聚合行情和账户回执，展示 Top20、P4、P3/C0 的收益与持仓 |
| [上游许可](third-party/README.md) · [架构决策](DECISIONS.md) · [主计划](plans/MASTER_PLAN.md) | 记录依赖归属、项目边界与维护流程 |

## 在另一台电脑继续开发

克隆仓库后，按[通用平台](platform/README.md)或[个人平台](personal/README.md)安装相应环境。两个目录都提供名为 `qtrade` 的 Python 包，应分别建虚拟环境。研究使用的 Qlib 环境也有[独立依赖](platform/requirements-qlib.txt)。离线验证与历史复现的输入要求见[研究说明](research/README.md)。

后续通用组件和 Top20 改动进入 `platform/`，个人账户实现进入 `personal/`，独立实验进入 `research/`，展示逻辑进入 `deploy/viewer-gateway/`。运行时保持 `LIVE_TRADING_ENABLED=false`。历史行情、模型权重、冻结意图、账本和凭据由运行方单独保存。
