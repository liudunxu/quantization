# 交易逻辑说明（当前最新）

> 本文档描述经过完整性审计与重构后的**实际生效逻辑**，含流程图、关键参数与实验结论。
> 代码为准；本文与 `configs/config.yaml` 同步。最后更新：2026-12-04。

## 0. 系统定位（先读这个）

经过多轮真实数据回测验证，本系统的**优势在风险管理（更低回撤），不在选股超额收益**：

- 数据 / 特征 / 标签 / 回测**全链路无未来函数（no look-ahead）**，结果可信。
- 每股 ML 策略与横截面选股在样本内**均跑不赢等权买入持有**；主要价值是熊市少亏。
- 唯一稳定的正面信号：把**全市场打分中位数当熊市风险开关**（弱市空仓），在深熊中显著降低回撤。
- 因此建议把系统用作**研究 / 筛选 / 风险管理工具**，而非"跑赢市场的策略"。

详见 §8 实验结论。

---

## 1. 端到端流程图

```mermaid
flowchart TD
    A[股票代码] --> B[数据获取<br/>多源自动降级]
    B --> C[特征工程<br/>200+ 维 · 无未来函数]
    C --> D[标签 create_labels<br/>未来收益硬门槛]
    D --> E[模型训练<br/>CatBoost 集成 + 特征选择]
    E --> F{使用路径}

    F -->|predict / scan| G[多模型集成预测]
    G --> H[EnsemblePredictor<br/>加权投票 + 置信度校准]
    H --> I[方向 + 置信度<br/>每日信号 / API]

    F -->|decide| J[13 策略回测对比]
    J --> K[严格多数投票<br/>平票 = HOLD]
    K --> L[ATR 建议仓位]

    F -->|cross_sectional 实验| M[全市场打分排序]
    M --> N[持有 top N 等权<br/>+ 排名缓冲 + 熊市空仓]

    subgraph 回测引擎 [诚实回测引擎]
        O[次日开盘成交]
        P[不利滑点 + 佣金 + 印花税]
        Q[T+1 / 手数 / 回撤熔断]
    end
    J -.使用.-> 回测引擎
    N -.使用.-> 回测引擎
```

---

## 2. 数据 → 特征

### 数据源（`src/data_providers/`）
| 市场 | 优先级 |
|------|--------|
| A股 | baostock → akshare → tushare → openbb → yfinance |
| 港股 | yfinance → openbb → akshare → tushare |
| 美股 | yfinance → openbb |

- 统一**前复权(qfq)**、成交量单位(股)、时区(naive midnight)、港股代码 5 位补零。
- 任一数据源异常自动降级，不中断；`data_providers.priority` 可在 config 调整。
- akshare 锁定 `==1.20.73`（接口频繁改名，升级前需测试）。

### 特征（`src/features/`，约 200+ 维）
- 技术：均线/RSI/MACD/布林/ATR/ADX/KDJ/MFI/CCI/形态/量价…
- qlib 风格 alpha、大盘/指数相对表现、beta(=cov/var)
- A股资金流、港股南向、新闻情绪、公司事件(分红除权)
- **清洗规则（防泄漏）**：仅历史 `ffill`；滚动/扩展分位裁剪；**禁 bfill、禁全样本 rank/quantile**。
- **基本面快照不进训练帧**（避免把今日 PE 贴到历史行）；仅 `get_latest_features` 展示用。
- 缓存新鲜度检查：缓存必须达到最新交易日，否则重取（不再用 14 天前数据当现价）。

---

## 3. 标签（核心设计，`src/models/trainer.py:create_labels`）

```mermaid
flowchart LR
    A[未来 forward_days 收益] --> B{> threshold?}
    B -->|是| C[return_score = +1]
    B -->|否| D[return_score = 0/-1]
    C --> E[composite = 0.6*return<br/>+ 0.15*trend + 0.15*momentum + 0.10*market]
    E --> F{composite >= 0.3<br/>且 未来收益 > threshold?}
    F -->|是| G[买入标签 1]
    F -->|否| H[持有 0]
    A -->|未来未知| I[NaN 丢弃]
```

- **硬门槛**：买入必须未来 `forward_days`(默认5) 日真实涨幅 > `threshold`(默认1%)；卖出对称。
- 当日指标（趋势/动量/大盘，合计 40%）**只能否决、不能发起**信号。
- 未来未知的尾部行 → NaN 丢弃（不伪造成 HOLD）。
- CatBoost / LightGBM / XGBoost **共用此函数**（消除三份复制）。
- 配置：`model.training.{forward_days, threshold, trend_weight, momentum_weight, market_weight}`。

---

## 4. 模型

- CatBoost 集成：5 个不同超参/种子（iterations 500 / depth 5 / lr 0.02 / l2 7）。
- 特征选择：CatBoost 重要性 60% + Spearman IC 40%，去相关(>0.95)，上限 60 维。
- 训练时**固化中位数填充值**，预测与训练一致。
- 多模型路径（predict）：CatBoost + LightGBM + XGBoost（后两者可选安装）。

---

## 5. 预测与信号融合（`src/predictors/ensemble_predictor.py`）

加权投票（**同源信号合并，避免重复计权**）：

| 信号源 | 权重 | 说明 |
|--------|------|------|
| ML 模型 | 0.35 | 独立 |
| 技术面 | 0.25 | 独立 |
| **趋势综合** | 0.20 | 动量/趋势强度/策略叠加/多时间框架**合并为一票** |
| 新闻情绪 | 0.10 | 独立 |
| alpha | 0.05 | 相对大盘 |
| 支撑阻力 | 0.05 | |

- **置信度 = 加权占比 × 准确率校准**（单调线性映射，上限 `min(accuracy*2, 0.85)`）。
- **无手工加分**（已删除 +0.18/+0.12/Top3/共识等所有虚构加成）。
- 方向需占比 ≥ 0.40，否则 NEUTRAL。

---

## 6. 两条决策路径（预测期/阈值已统一）

### predict.py / scan.py（每日信号、API、Web）
- 读 `model.training` 的 forward_days/threshold；多模型集成 → EnsemblePredictor → 方向+置信度。
- 训练/评估切分带 **purge**（剔除 forward_days 前视行）；评估按预测期收益打分。
- 预测缓存 24h（含参数键）；`scan --slow` 真正重训。

### decide.py（综合决策）
- 训练 → **13 策略**（9 规则 + 4 ML）回测对比 → **严格多数投票**（平票/全错 = HOLD）。
- 同一 market_key 贯穿回测与投票（修复 HK/US ML 策略被踢出投票的 bug）。
- ATR 建议仓位（现金上限约束，不强制最小手数）。

---

## 7. 回测撮合与风控（`src/backtest/engine.py`）

### 诚实撮合
- 信号日收盘 → **次日开盘成交**（无同 bar 成交）。
- 买入 `open*(1+slippage)`、卖出 `open*(1-slippage)`（**始终不利方向**）。
- 佣金 0.1% + A股卖出印花税 0.05%；权益按原始收盘估值。
- A股 **T+1**（当日买入不可当日卖）；买入按手数取整。
- 无强制建仓；止损/止盈按平均成本、跳空感知；回撤分级减仓 + 熔断停交易。
- 胜率按**平均成本**计算。

### 当前生效参数（`configs/config.yaml: backtest`）
| 参数 | 默认 | 说明 |
|------|------|------|
| `risk_per_trade` | 0.01 | 每笔风险占账户 1% |
| `atr_multiplier` | 1.2 | 止损距离 = 1.2×ATR |
| `signal_cooldown` | 0 | 交易后 N 天忽略反向信号（关闭） |
| `commission` | 0.001 | 佣金 |
| `slippage` | 0.001 | 滑点 |
| `sell_tax_a_share` | 0.0005 | A股卖出印花税 |
| `max_drawdown_threshold` | 0.20 | 回撤熔断 |

> 实测：加大 risk_per_trade / 放松熊市过滤都**更差**，故保持保守默认。

### 持仓账本（`src/risk/manager.py`）
- FIFO 已实现盈亏；现金 = 本金 − 持仓成本 + 已实现盈亏。
- **分币种**统计（CNY/HKD/USD），不混加；原子写；损坏报错保留备份。
- 开仓校验（股数/价格>0，止损<买入<止盈）；无止损按 7% 默认风险计。

---

## 8. 横截面选股（实验，`src/backtest/cross_sectional.py`）

```mermaid
flowchart LR
    A[全市场每股模型打分<br/>buy_prob - sell_prob] --> B[按分排序]
    B --> C{中位数 < 熊市阈值?}
    C -->|是| D[空仓]
    C -->|否| E[排名缓冲: 持仓跌出 top N+buffer 才换]
    E --> F[持有 top N 等权]
    F --> G[次日开盘调仓<br/>含成本]
```

- 运行：`python scripts/cross_sectional.py --sweep --max-stocks 64`（按市场分组）。
- 参数：top_n / rebalance / rank_buffer / bear_cash / bear_threshold。

### 实验结论（64 只 watchlist，120 天持有期）

| 方向 | 结论 |
|------|------|
| 加大仓位风险 1%→2/3% | **更差**（收益↓回撤↑）→ 保持 1% |
| 标签重构（未来收益硬门槛） | 准确率↑，**收益持平** → 保留（无泄漏） |
| 降换手（冷却期/高门槛） | 冷却 10 天平均略优，个股分歧 → 可配置默认关 |
| 横截面选股 | A股跑输持有；**港股深熊 +熊市空仓跑赢持有 11-15%** |
| 池化训练（数据量×40） | IC 仍为负 → 无帮助（不是数据量问题） |
| 预测期 5→20 日 | 训练段因子 ICIR 0.32→0.74（信号更强） |
| **高 IC 因子样本外验证** | **训练段 ICIR 0.5-0.74 的因子，持有段 IC 翻负（−0.08/−0.18），涨跌两种状态都为负 → 信号跨期不稳定** |

**核心规律（多轮一致）**：
1. 选股**无稳定超额优势**——每股模型、池化、横截面、高 IC 因子组合，样本外都跑不赢被动持有。
2. 技术因子信号**非平稳**：训练段强（ICIR 0.7）的因子，换个时间段符号翻转。这是模型 IC≈0 的根因。
3. **唯一稳定的价值是风险管理**：熊市降低敞口（空仓/减仓）能持续降低回撤。

**定位建议**：把系统用作**研究/筛选 + 风险管理工具**，而非"跑赢市场的 alpha 策略"。
要追求真实超额，需换更有信息量的数据（点时基本面、另类数据、跨资产）或不同市场/标的，
而非继续调当前技术特征的模型/参数。

研究脚本：`scripts/accuracy_lab.py`（每股vs池化）、`scripts/feature_ic.py`（因子IC）、
`scripts/factor_lab.py`（样本外因子组合）、`scripts/cross_sectional.py`（横截面）。

### 单股涨跌预测专项结论（核心目标）

`scripts/direction_eval.py`（训练/校准/测试三段分离，28 只，等渗校准）：

| 预测期 | ML 方向准确率 | 趋势 MA50 | 趋势 MA100 | 猜多数基线 |
|--------|--------------|----------|-----------|-----------|
| 5日 | 0.545 | 0.530 | 0.538 | 0.547 |
| 10日 | 0.497 | 0.556 | 0.552 | 0.577 |
| 20日 | 0.509 | **0.590** | 0.587 | 0.606 |

- **趋势信号（价格 vs 自身 MA50/100）在 10/20 日胜过 ML 模型**；预测期越长越准。
- ML 模型对单股方向**无增益**（≈基线或更差），且概率几乎都挤在 0.5（自身无把握）。
- 概率校准（等渗）改善 Brier（0.277→0.256）但不创造准确率。
- **现实天花板 ~55-60%**，且很大部分是市场整体漂移，非选股能力。
- **实用方案**：单股做 **20日视角 + 价格相对 MA50 趋势**（已接入预测输出 `trend_ma50`/
  `momentum_20d` 与页面展示），比黑箱 ML 更准更简单。
- 组合层面：等权篮子 + 趋势择时（close>MA50）在 701 天全历史上 **Sharpe 1.05→1.40、
  回撤 −45%→−18%**（A股），是实测最稳健的优势（`scripts/risk_managed.py`）。
- **单股趋势交易 P&L**（`scripts/trend_backtest.py`，TrendMAStrategy，含成本）：
  A股 MA50 平均 +6.0% / 回撤 5.9% / Sharpe 0.31，**大幅跑输买入持有（+125%，强牛窗口）**。
  回撤小但吃不到涨幅；引擎保守 ATR 仓位 + 个股频繁穿均线是主因。
  → **单股趋势交易不划算；稳健优势在组合层面趋势风控（分散+满仓择时），不在单股。**

---

## 9. 运行与部署

| 方式 | 地址 | 说明 |
|------|------|------|
| 本地 | `python scripts/predict.py --serve` → http://localhost:8000 | Web UI + API |
| 交互应用 | https://quantization.onrender.com | Render 免费，公开 |
| 每日信号 | https://liudunxu.github.io/quantization | Actions 交易日 06:30 自动扫描→Pages |

- Web UI 股票列表动态读 `/watchlist`（联动 `stocks.txt`）；支持按方向/置信度排序。
- **市场状态 + 建议仓位**（组合趋势风控，实测最稳优势）已产品化：
  - `scripts/market_regime.py` 按市场算等权篮子相对 MA50/100/200 的多空 + 0/100 建议仓位。
  - 每日信号页顶部横幅展示；交互应用经 `/market-regime` API（缓存 1h、启动预热、并发去重）展示。
- 详见 `RENDER_DEPLOY.md`。

---

## 10. 关键文件索引

| 文件 | 职责 |
|------|------|
| `src/models/trainer.py` | `create_labels` + CatBoost 集成 + `predict_scores` |
| `src/features/combinator.py` | 特征合并（时区/后缀/防泄漏） |
| `src/predictors/ensemble_predictor.py` | 加权投票 + 置信度校准 |
| `src/backtest/engine.py` | 诚实回测引擎 |
| `src/backtest/cross_sectional.py` | 横截面组合（实验） |
| `src/risk/manager.py` | 持仓账本 / 仓位 / 止损 |
| `scripts/decide.py` | 综合决策（多策略投票） |
| `scripts/predict.py` | 预测 + HTTP API + Web UI |
| `scripts/scan.py` / `build_report.py` | 每日扫描 / 静态报告（趋势排序 + 市场状态横幅） |
| `scripts/market_regime.py` | 市场状态 + 建议仓位（等权篮子趋势风控） |
| `scripts/trend_backtest.py` | 单股趋势策略 P&L 验证（vs 买入持有） |
| `scripts/cross_sectional.py` | 横截面回测运行器 |
| `configs/config.yaml` | 全部生效参数 |
