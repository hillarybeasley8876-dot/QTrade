# QTrade

QTrade 是面向 A 股、场内 ETF 和指数的量化研究、历史回测和模拟交易工作台。系统使用历史或显式接入的行情验证研究结果，并通过独立的模拟账本记录订单、成交和对账。

[打开 QTrade 模拟交易看板](https://protection-jpg-formula-connectivity.trycloudflare.com/dashboards/)。页面从运行中的服务读取行情和模拟账户。临时隧道重启后地址可能变化。

| 目录 | 内容 |
| --- | --- |
| [platform/](platform/README.md) | 通用研究工作台、数据管道、PAPER 控制面和 Top20 模拟策略运行入口 |
| [personal/](personal/README.md) | 个人研究工作台、五股组合规则、P3/C0 与 P4 模拟研究及独立账本运行入口 |
| [deploy/viewer-gateway/](deploy/viewer-gateway/README.md) | 统一收益看板与个人模拟研究入口，支持公开浏览 Top20 和个人模拟账户 |
| [运行逻辑](docs/platform.md) | 数据、研究、模拟和各服务之间的运行关系 |
| [third-party/](third-party/README.md) | 上游许可原件和项目归属 |

两条代码线各自包含 Python 包、Web 前端、依赖定义和适用的测试。从相应目录安装到独立的虚拟环境。新实例通过显式配置绑定自己的数据、状态、鉴权与服务地址。

组合 → 风控 → OMS → 执行 → 模拟网关是统一下单路径。系统在 HALTED 状态停止接受新风险，恢复要求人工操作和成功对账。`LIVE_TRADING_ENABLED=false`。

此仓以独立源码快照为起点。历史行情、模型权重、运行配置、账本和原现场验收资料由其维护者独立保管。各目录的离线复现使用合成数据。历史证据校验功能需要由操作者提供相应的原始输入和校验值。
