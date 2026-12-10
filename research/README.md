# 研究项目与复现

| 目录 | 主要流程 | 验证重点 |
| --- | --- | --- |
| [Top20 调仓周期](top20-cadence/) | 同一七会话窗口内回放 5/2、5/3、1/3、2/3。前一个数是检查间隔，后一个数是最多替换只数 | 共用评分和行情，分别统计成交、费用和收益。七个会话只覆盖短期样本 |
| [个人四席 Top20](personal-top20-30k-20261208/) | scores 生成及滚动验证评分，factors 准备面板和席位标签，replay 执行四席组合，evaluation 对照原生订单、账户和 ETF | 同时检查整手数量、现金、拒绝、费用后收益及样本日期 |
| [个人收益研究](personal-profit-research-20261208/) | baseline 读取基线，heads 和 calibration 评估候选评分，actions 核对公司行动，replay 回放、归因并核对门槛 | 保留原始输入哈希、停机前已完成区间和未完成区间 |
| [个人 ETF](personal-etf-research-20261208/) | universe.csv 定义研究池，native_etf.py 和 etf_replay.py 实现模拟与回放，forward_etf.py 和 reconcile_paper.py 跟踪前瞻账户 | C03、C07 分开保存冻结记录和账本。迟到观测保留实际到达时间 |

## 本地验证

在仓库根目录，使用已经安装 pytest 的个人研究 Python 环境。原生回放还需要[固定的 Qlib 依赖](../personal/requirements-qlib.txt)。以下例子分别适用于 Bash 和 PowerShell。

```bash
export LIVE_TRADING_ENABLED=false
export PYTHONPATH="$PWD/personal/src:$PWD/personal:$PWD/personal/tests"
python -m pytest research/personal-etf-research-20261208/test_forward_etf.py research/personal-top20-30k-20261208 research/personal-profit-research-20261208
```

```powershell
$env:LIVE_TRADING_ENABLED = 'false'
$env:PYTHONPATH = "$PWD/personal/src;$PWD/personal;$PWD/personal/tests"
python -m pytest research/personal-etf-research-20261208/test_forward_etf.py research/personal-top20-30k-20261208 research/personal-profit-research-20261208
```

历史回放需要相应的行情、评分、公司行动和原始合同。设置 `QTRADE_DATA_ROOT` 指向按原项目子目录组织的输入根目录。部分脚本另接受显式输入路径，历史案例工具依赖其对应的封存目录。ETF 分红研究需要经核验的每份派息记录。研究目录中的汇总和交易日历可供检查策略门槛与计划，完整历史收益需结合原始输入复算。

已有前瞻账户还需要原始源码指纹、冻结目标、观测回执与连续账本。迁移既有账户时应先验证原版本并对账。仅有源码或行情开发包不足以接续原账户。β 对照安装器要求独立输出目录以隔离基线和实验版本。
