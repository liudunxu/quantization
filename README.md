# Quantization — 股票趋势研究与组合风控（A股 / 港股 / 美股）

[![CI](https://github.com/liudunxu/quantization/actions/workflows/ci.yml/badge.svg)](https://github.com/liudunxu/quantization/actions/workflows/ci.yml)

把每日行情变成**可验证、可复盘、可停止**的研究信号：固定 MA50 基线、宽基 ETF 篮子、次日开盘执行回溯、成本压力测试、实时/回放分离统计和前向样本门槛。**没有正期望证据时宁可空仓，不硬造交易。**

| 页面 | 地址 | 内容 |
|------|------|------|
| 每日信号 | https://stock.zkwatcher.top/ | 今日摘要 + 五类分区研究区；信号搜索/筛选、手机股票卡片、单股深链接 |
| 交互应用 | https://quantization.onrender.com/ | 单股 MA50 研究、批量扫描、市场篮子状态 |
| 静态 JSON API | https://stock.zkwatcher.top/api.json | 与每日页同源，可跨域读取 |

> 先读 [docs/TRADING_LOGIC.md](docs/TRADING_LOGIC.md)：当前生效逻辑、执行口径与实测结论。
> 本项目仅供研究参考，不构成投资建议；不保证收益，也不连接券商自动下单。

## 当前结论

- **ML 已从方向路径移除**：实测对单股方向无优势，且重训成本高。
- OpenRouter 决策模型只做**影子研究**，不参与线上信号：同一请求输出 1 日/5 日概率，按股票固定分为
  control 与风险增强组，独立记录命中率、基线超额和 Brier；另按反转/高波动分桶，评估概率校准与弃权覆盖率。
- 公告重要性与技术形态通过每日一次的批量风险简报联动，输出客观观察条件和白名单引用，不改变交易信号。
- LLM 共享当日上下文：突发事件带来源日期；情绪使用趋势宽度/风险事件占比等代理；外部指数、VIX、美元、
  美债收益率、黄金和原油按各自最近完成交易日计算；FRED 提供美国利率/CPI/就业现值并标注非历史 vintage。
- **A 股逐股“7 选 1 最佳规则”已移除**：全量前缀 walk-forward 中，混合规则命中率 50.81%，低于固定 MA50 的 50.91%，方向收益也更低。
- 单股方向统一为 **价格 vs 自身 MA50**；页面显示真实 MA50 偏离，不把 `confidence` 当上涨概率。
- 中期趋势与短期风险分开展示：完整收盘 K 线上的看跌吞没、外包线、突破失败、三只乌鸦/三连阴、
  MACD 红柱收缩和短期支撑变化进入 `risk_flags`；UP 股票出现短期反转标记时进入「注意风险」，
  形态不直接改变 MA50 主方向。ATR 只提示波动风险，技术指标按趋势/动量/通道/量价分组后投票。
- 更值得跟踪的是 **宽基 ETF / watchlist 篮子趋势风控**：趋势仓位 + 波动率目标。
  原「A 股 ETF 放量日强制满仓」覆盖已下线（2026-12-28 复核：6 年次日开盘口径下宽基 ETF 规则 Sharpe 从 1.36 降到 0.64），
  放量只作信息提示并附「未采用覆盖」的回溯对照。
- **篮子口径已复核**：现行 watchlist 篮子是「各成分首日归一化后取均值」（初始等股数、权重随涨幅漂移），
  不是每日再平衡等权。同一规则换构造后，A 股 watchlist 篮子超额落在 −3%~+15%、港股 +26%~+40%、
  宽基 ETF 稳定在 +13%~+15%；**回撤改善在全部构造下成立**——可依赖的是风险管理，不是超额收益。
- 历史回溯已按**次日开盘调仓、换仓成本、同篮子买入持有**重算，并做前后半段和成本压力测试；但仍有幸存者偏差、分数仓位和容量限制，不能当作收益承诺。
- 每日前向模拟必须同时满足样本量和收益方向门槛；当前不足时只研究，不交易。
- 复盘同时给出最近 10 个信号日的滚动合计，已退出 watchlist 的代码单列；命中率区间按信号日聚类，
  不再把同日高度相关的样本当成独立观测。

## 主要能力

### 数据与正确性

- 多数据源自动降级，Supabase 持久化行情；扫描完成一次收盘验证后，下游只读已验证 bar。
- 新鲜度之外检查历史充足度；按市场固定本次运行数据水位，避免跨收盘混入未验证盘中日 K。
- 已完成交易日与 `target_date` 按交易所自身日历计算（`exchange-calendars` 的 XSHG/XHKG/XNYS，含港股半日市 12:00 收盘与美股夏令时，不再共用 A 股日历或 `BDay`）。
- 港股半日市（圣诞夜、除夕等）Yahoo 零成交量平线坏 bar：近 55 天内用 30 分钟线真实 OHLCV 补正，更旧的剔除；
  存储读取与写入双向拦截，`repair_bars` 每日清理库内历史零量坏 bar 并按各自市场日历补数。
- 禁止未来函数；缓存、指数和原始价格均按已完成交易日裁剪。
- 免 Key 公共数据：巨潮 A/H 公司公告用于事件审计与点评；HKMA HIBOR/银行体系总结余仅作港股研究上下文。
- Supabase `api_cache` 读穿缓存覆盖公告、新闻、HKMA、免费模型列表、点评和决策判断，减少重复 API 调用；API 失败时回退过期缓存（告警，不静默）。
- 每日扫描结果与报告各区块落 Supabase 快照；某步失败时页面自动回退最近成功快照并显著标注「X 日快照，今日更新失败」（信号快照超过 7 天则保留扫描失败页）。

### 信号与研究

- 单股：统一固定 MA50 基线，附 MA50 偏离、20 日动量、分组技术因素和可折叠短期风险标记。
- 组合：等权篮子 MA50 趋势仓位 + 波动率目标（ETF 放量仅提示、不改仓位）；宽基 ETF 单独列为研究篮子。
- `execution_research`：次日开盘调仓、按仓位变化扣费、买入持有对比、Sharpe、最大回撤、换仓和前后半段拆分；
  A 股与宽基 ETF 额外附 `spike_overlay_research`（已下线的放量满仓覆盖对照）。
- 港股 ADR 跳空和日历效应仅作研究展示；跳空不能用于当日建仓。
- OpenRouter Decisions：每日随机最多 30 只，同次输出 1 日/5 日概率；control/risk 固定分组消融，
  独立评分命中率与 Brier；最多 10 条公告重要性，另用一次批量请求生成最多 3 只股票的有引用风险简报。
- AI 市场点评读取趋势、技术分组和最多 5 只股票的短期风险标记；趋势与风险冲突必须同时说明，仍不预测涨跌。

### 复盘与防过拟合

- 观点写入不可变台账，实时与历史回放分开统计；每日只重算实时观点。
- 命中率与最好恒定方向基线比较，须同时满足 ≥30 条且 ≥10 个信号日才公布；95%CI 按信号日做 CR1 聚类稳健估计，负超额指标一律标低重要度。
- 可执行模拟按次日开盘入场，A 股遵守 T+1，扣除 20bp 往返假设成本；DOWN 只表示回避/减仓，不虚构做空收益。
- 除均值外提供中位数、极值、正收益笔数，以及按信号日等权的收益和正收益天数。
- `sample_ready` + `session_returns_positive` 共同决定 `research_gate_pass`；门槛通过也不是盈利保证。

### 页面与运行

- 首屏直接给出空仓/研究仓位、门槛状态、数据日期和复盘覆盖率；数据不完整标记 `degraded`。
- 技术原因、AI 点评与 AI 决策研究默认折叠；决策卡展示影子样本进度、模型方向和公告重要性，不进入主信号。
- 首屏新增 20 日相对强弱排名（评分 = 价格 vs MA50，前 15 名含因子分项）；横截面研究显示该评分
  1 日 RankIC≈0.005、20 日≈0.08，因此 1 日看涨/看跌标注为研究口径，台账评估周期扩为 1/5/10/20 日。
- 每日任务约 4–5 分钟；GitHub cron 漏跑时可由备用触发器补跑。

## 快速开始

```bash
uv sync --extra serve --extra dev
uv run python scripts/predict.py --serve
# 浏览器打开 http://localhost:8000/
```

可选 extras：`--extra openbb`、`--extra sentiment`、`--extra ml`（仅兼容旧研究代码）。

## 命令行

```bash
# 单股研究（方向 + MA50 偏离 + 动量 + 预测窗口）
uv run python scripts/predict.py --stock 0700.HK
uv run python scripts/predict.py --stock 600036.SH --output json

# 批量预测 / 扫描 watchlist
uv run python scripts/predict.py --batch "000001.SZ,0700.HK,AAPL"
uv run python scripts/scan.py --slow --jobs 4 --top 100

# 市场篮子状态 + 开盘执行回溯
uv run python scripts/market_regime.py --execution-stats

# 信号台账：每日实时统计 / 手动完整统计
uv run python scripts/signal_ledger.py record --signals signals.json
uv run python scripts/signal_ledger.py stats --live-only --out signal_stats.json
uv run python scripts/signal_ledger.py stats --out signal_stats_full.json

# 当日事件 / 情绪代理 / 外部市场与宏观上下文
uv run python scripts/llm_context.py --signals signals.json \
  --regime market_regime.json --news news.json --calendar calendar.json \
  --out market_context.json

# OpenRouter 决策模型：1/5 日影子概率 / 公告重要性 / 方向与概率评分
uv run python scripts/llm_decisions.py shadow --signals signals.json \
  --regime market_regime.json --context market_context.json --out decisions.json
uv run python scripts/llm_decisions.py news --out news_decisions.json
uv run python scripts/llm_risk_brief.py --signals signals.json \
  --news-decisions news_decisions.json --context market_context.json --out risk_brief.json
uv run python scripts/signal_ledger.py stats --source shadow --out decision_stats.json
uv run python scripts/llm_decisions.py score --out decision_quality.json

# 生成静态每日信号页
uv run python scripts/build_report.py signals.json site/ market_regime.json
```

## HTTP API（`predict.py --serve`）

| 端点 | 方法 | 说明 |
|------|------|------|
| `/` | GET | 零依赖 Web 页面 |
| `/health` | GET | 健康检查与看门狗启用状态 |
| `/predict/quick` | GET | 标准研究预测（与每日页同源） |
| `/predict` | GET | 完整参数预测 |
| `/predict/cache` | GET | 缓存预测结果 |
| `/predict/batch` | GET | 批量预测 |
| `/stocks` | GET | 股票列表（按区域） |
| `/stocks/{code}/info` | GET | 股票信息 |
| `/watchlist` | GET | 当前 watchlist |
| `/market-regime` | GET | 篮子趋势状态（缓存 1h） |

设置 `INTERNAL_API_SECRET` 后，预测类 API 需要 `X-Internal-Auth` 头。

## 每日信号页（GitHub Pages）

`.github/workflows/daily-signals.yml` 在交易日开盘前运行：

1. 扫描 watchlist，补全并验证行情；
2. 计算 3 只宽基 ETF 的放量提示（仅信息展示，不改仓位）；
3. 后续步骤固定数据水位并只读 Supabase；
4. 计算篮子状态和开盘执行回溯；
5. 可选采集决策模型影子观点和公告重要性，并保存研究产物；
6. 记录实时观点、计算基线/区间、复盘可执行收益；
7. 生成静态页与 `api.json` 并发布 Pages。

手动触发：

```bash
gh workflow run daily-signals.yml
```

GitHub `schedule` 可能延迟或漏跑，备用触发方案见 [RENDER_DEPLOY.md](RENDER_DEPLOY.md)。

## 配置与股票池

- 生效参数：`configs/config.yaml`
- watchlist：`stocks.txt`
- 数据源优先级：`data_providers.priority`
- 模型训练兼容配置：`model.training` / `model.catboost`（不在当前方向路径）
- 缓存：SQLite，设置 Upstash 环境变量后可启用 Redis 混合缓存

## 项目结构

```
├── scripts/
│   ├── predict.py               # 预测 + HTTP API + Web UI
│   ├── scan.py                  # 每日扫描 watchlist
│   ├── build_report.py          # 静态每日信号页
│   ├── market_regime.py         # 篮子趋势 / 波动率 / ETF 放量 / 开盘执行回溯
│   ├── signal_ledger.py         # 观点台账、基线、区间、实时统计
│   ├── review.py                # 收盘研究 + 可执行模拟复盘
│   ├── etf_volume.py            # ETF 放量研究
│   ├── hk_gap.py                # 港股 ADR 跳空研究（不可建仓）
│   └── calendar_signal.py       # 日历效应研究
├── src/
│   ├── data_providers/          # 多源行情、Supabase 存储
│   ├── features/                # 技术 / 市场 / 行业 / 情绪 / 事件 / alpha
│   ├── predictors/              # MA50、技术信号、规则 walk-forward 研究
│   ├── pipelines/               # 数据 / 模型流水线
│   ├── display/                 # 输出格式化
│   ├── utils/                   # 缓存 / 配置 / 交易日历 / 股票信息
│   └── web/index.html           # 零依赖单文件 Web 页面
├── configs/config.yaml
├── stocks.txt
├── docs/TRADING_LOGIC.md
└── tests/
```

## 测试

```bash
uv run python -m pytest tests/ -q
uv run python -m ruff check src/ scripts/ tests/
```

## 部署

见 [RENDER_DEPLOY.md](RENDER_DEPLOY.md)（本地 / Render / GitHub Pages / 每日报告看门狗）。
