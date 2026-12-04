# 交易逻辑说明（当前最新）

> 本文档描述**实际生效逻辑**：两条产品链路（交互应用 + 每日信号页）及其训练/特征上下游，
> 含关键参数与实测结论。代码为准；本文与 `configs/config.yaml` 同步。最后更新：2026-12-04。
>
> 范围：回测引擎、规则策略、组合账本与研究脚本已从仓库移除（历史结论见 §8，
> 需要复现时从 git 历史取回）。

## 0. 系统定位（先读这个）

经过多轮真实数据验证，本系统的**优势在风险管理（更低回撤），不在选股超额收益**：

- 数据 / 特征 / 标签**全链路无未来函数（no look-ahead）**。
- 每股 ML 模型在样本内**跑不赢等权买入持有**；主要价值是熊市少亏。
- 唯一稳定的正面信号：**组合层面的趋势风控**（市场跌破趋势线时降敞口）。
- 因此把系统用作**研究 / 筛选 / 风险管理工具**，而非"跑赢市场的策略"。

详见 §8 实测结论。

---

## 1. 端到端流程

```mermaid
flowchart TD
    A[股票代码] --> B[数据获取<br/>多源自动降级]
    B --> C[特征工程<br/>200+ 维 · 无未来函数]
    C --> D[标签 create_labels<br/>未来收益硬门槛]
    D --> E[模型训练<br/>CatBoost 集成 + 特征选择]
    E --> F[EnsemblePredictor<br/>加权投票 + 置信度校准]
    F --> G[方向 + 置信度 + 趋势信号<br/>trend_ma50 / momentum_20d]
    G --> H[交互应用<br/>单股 / 批量 / 市场状态]
    G --> I[每日信号页<br/>趋势排序 + 市场状态横幅]
    J[watchlist 篮子] --> K[market_regime<br/>等权篮子 vs MA50/100/200]
    K --> H
    K --> I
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
- **基本面快照不进训练帧**（避免把今日 PE 贴到历史行）。
- 缓存新鲜度检查：缓存必须达到最新交易日，否则重取。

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
- CatBoost / LightGBM / XGBoost **共用此函数**。
- 配置：`model.training.{forward_days, threshold, trend_weight, momentum_weight, market_weight}`。

---

## 4. 模型

- CatBoost 集成：5 个不同种子（iterations 500 / depth 5 / lr 0.02 / l2 7）。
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

- **置信度 = 加权占比 × 准确率校准**（上限 `min(accuracy*2, 0.85)`，下限 `max(accuracy*0.8, 0.35)`）。
- **无手工加分**（已删除 +0.18/+0.12/Top3/共识等所有虚构加成）。
- 方向需占比 ≥ 0.40，否则 NEUTRAL。

---

## 6. 预测入口（`scripts/predict.py` / `scripts/scan.py`）

- 读 `model.training` 的 forward_days/threshold；多模型集成 → EnsemblePredictor → 方向+置信度。
- 训练/评估切分带 **purge**（剔除 forward_days 前视行）；评估按预测期收益打分。
- 预测缓存 24h（含参数键）；`scan --slow` 真正重训。
- 输出附带趋势信号 `trend_ma50` / `trend_gap` / `momentum_20d` 与预测窗口终点 `target_date`。

---

## 7. 市场状态与建议仓位（`scripts/market_regime.py`）

实测最稳的优势（组合趋势风控）已产品化：

- 每个市场把 watchlist 成分股**等权组成篮子**，每只股票按**自身首个有效收盘**归一化后取均值
  （不能用日期并集首日做基准——历史较短的股票会整列变 NaN 被静默剔除，篮子就只剩 1-2 只股票）。
  输出 `contributing` 表示实际参与计算的只数，页面与 CLI 都展示。
- 篮子收盘 **站上 MA50 → 多头，建议仓位 100%**；**跌破 → 空头，建议 0%**（回测用的 0/100 规则）。
- MA100 / MA200 作辅助确认（展示"几根均线上方"）。
- 每日信号页顶部横幅展示；交互应用经 `/market-regime` API 展示
  （缓存 1h、启动预热、并发去重）。

---

## 8. 实测结论（历史实验，脚本已移除）

### 单股涨跌预测（核心目标，28 只，训练/校准/测试三段分离）

| 预测期 | ML 方向准确率 | 趋势 MA50 | 趋势 MA100 | 猜多数基线 |
|--------|--------------|----------|-----------|-----------|
| 5日 | 0.545 | 0.530 | 0.538 | 0.547 |
| 10日 | 0.497 | 0.556 | 0.552 | 0.577 |
| 20日 | 0.509 | **0.590** | 0.587 | 0.606 |

- **趋势信号（价格 vs 自身 MA50/100）在 10/20 日胜过 ML 模型**；预测期越长越准。
- ML 模型对单股方向**无增益**（≈基线或更差），概率几乎都挤在 0.5。
- 概率校准（等渗）改善 Brier（0.277→0.256）但不创造准确率。
- **现实天花板 ~55-60%**，且很大部分是市场整体漂移，非选股能力。
- 实用方案：单股做 **20日视角 + 价格相对 MA50 趋势**（已接入输出与页面）。

### 组合层面

- 等权篮子 + 趋势择时（close>MA50）在 701 天全历史上 **Sharpe 1.05→1.40、
  回撤 −45%→−18%**（A股）——实测最稳健的优势，即 §7 的产品化信号。
- 单股趋势交易（含成本）：A股 MA50 平均 +6.0% / 回撤 5.9% / Sharpe 0.31，
  **大幅跑输买入持有（+125%，强牛窗口）**。
  → **单股趋势交易不划算；稳健优势在组合层面趋势风控（分散+满仓择时）。**

### 核心规律（多轮一致）

1. 选股**无稳定超额优势**——每股模型、池化、横截面、高 IC 因子组合，样本外都跑不赢被动持有。
2. 技术因子信号**非平稳**：训练段强（ICIR 0.7）的因子，换个时间段符号翻转。这是模型 IC≈0 的根因。
3. **唯一稳定的价值是风险管理**：趋势向下时降低敞口能持续降低回撤。
4. 要追求真实超额，需换更有信息量的数据（点时基本面、另类数据、跨资产），而非继续调技术特征参数。

---

## 9. 运行与部署

| 方式 | 地址 | 说明 |
|------|------|------|
| 本地 | `python scripts/predict.py --serve` → http://localhost:8000 | Web UI + API |
| 交互应用 | https://quantization.onrender.com | Render 免费，公开 |
| 每日信号 | https://liudunxu.github.io/quantization | Actions 交易日 06:30 自动扫描→Pages |

- Web UI 股票列表动态读 `/watchlist`（联动 `stocks.txt`）；支持排序。
- 详见 `RENDER_DEPLOY.md`。

---

## 10. 关键文件索引

| 文件 | 职责 |
|------|------|
| `scripts/predict.py` | 预测 + HTTP API + Web UI |
| `scripts/scan.py` / `build_report.py` | 每日扫描 / 静态报告（趋势排序 + 市场状态横幅） |
| `scripts/market_regime.py` | 市场状态 + 建议仓位（等权篮子趋势风控） |
| `scripts/prediction_strategies.py` | 个股/市场预测策略配置 |
| `src/models/trainer.py` | `create_labels` + CatBoost 集成 + `predict_scores` |
| `src/features/combinator.py` | 特征合并（时区/后缀/防泄漏） |
| `src/predictors/ensemble_predictor.py` | 加权投票 + 置信度校准 |
| `src/predictors/technical_signals.py` | 技术信号生成 |
| `src/pipelines/` | 数据 / 模型流水线 |
| `src/data_providers/` | 多源数据获取 |
| `src/utils/` | 缓存 / 配置 / 股票信息 / 重要日期 / 策略参数 |
| `configs/config.yaml` | 全部生效参数 |
