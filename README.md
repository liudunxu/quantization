# 股票趋势筛选与市场风控系统（A股 / 港股 / 美股）

基于最新收盘研究**下一交易日收盘到收盘**方向，提供两个免费在线页面。该口径包含开盘前无法事后获得的跳空，不等于可执行收益；A 股新买入还受 T+1 限制：

| 页面 | 地址 | 内容 |
|------|------|------|
| 交互应用 | https://quantization.onrender.com | 单股预测（趋势信号 + 逐股规则）、批量扫描 |
| 每日信号 | https://liudunxu.github.io/quantization | 交易日 06:30 自动更新：市场状态横幅 + 个股趋势强度排序 |

> **先读 [docs/TRADING_LOGIC.md](docs/TRADING_LOGIC.md)**：当前生效逻辑 + 实测结论。
> 核心结论：ML 模型对单股方向**无优势**（≈基线），已从方向路径移除；历史研究中**价格相对 MA50 的趋势**仅略优（约 52% vs ML ≈50%），实时表现需看台账。
> 页面保留 watchlist 篮子的研究仓位，但已移除未经净收益验证的「今日操作参考」个股买卖推荐。
> 实测有效的是**条件窗口**：ETF 放量日（57–62%）、港股开盘跳空（~65%，不可建仓）、月末/节前日历效应。
> 现实方向准确率天花板 ~52–55%。仅供研究参考，不构成投资建议。

---

## 快速开始

```bash
uv sync --extra serve                 # 或: pip install -r requirements.txt fastapi uvicorn
uv run python scripts/predict.py --serve
# 浏览器打开 http://localhost:8000/
```

可选 extras：`--extra ml`（lightgbm/xgboost）、`--extra openbb`、`--extra sentiment`、`--extra dev`（pytest/ruff）。

## 命令行

```bash
# 单股预测（方向 + 趋势强度 + 趋势信号 + 预测窗口终点）
python scripts/predict.py --stock 0700.HK
python scripts/predict.py --stock 000001.SZ --output json

# 批量预测 / 列出股票 / 指数
python scripts/predict.py --batch "000001.SZ,0700.HK,AAPL"
python scripts/predict.py --list cn
python scripts/predict.py --index 000001

# 扫描 watchlist（stocks.txt）
python scripts/scan.py                      # 扫描 watchlist
python scripts/scan.py --slow --jobs 4 --top 100   # 长窗口 + 4 并发（每日 CI 用法）
python scripts/scan.py --zone hk --direction up --output json

# 市场状态 + 建议仓位（等权篮子 vs MA50/100/200）
python scripts/market_regime.py
# 附加次日开盘调仓、换仓成本、同篮子买入持有对比的回溯研究
python scripts/market_regime.py --execution-stats

# 生成静态每日信号页
python scripts/build_report.py signals.json site/ market_regime.json
```

## HTTP API（`predict.py --serve`）

| 端点 | 方法 | 说明 |
|------|------|------|
| `/` | GET | Web 页面 |
| `/health` | GET | 健康检查 |
| `/predict` | GET | 股票预测（完整参数） |
| `/predict/quick` | GET | 标准预测（250 天窗口，与每日页同源） |
| `/predict/cache` | GET | 缓存的预测结果 |
| `/predict/batch` | GET | 批量预测 |
| `/stocks` | GET | 股票列表（按区域） |
| `/stocks/{code}/info` | GET | 股票信息 |
| `/watchlist` | GET | 当前 watchlist（页面动态加载） |
| `/market-regime` | GET | 各市场篮子趋势状态 + 建议仓位（缓存 1h） |

设置环境变量 `INTERNAL_API_SECRET` 后，预测类 API 需要 `X-Internal-Auth` 头
（页面"高级设置"里填，存浏览器 localStorage）。

## 每日信号页（GitHub Pages）

`.github/workflows/daily-signals.yml` 每个交易日北京时间 06:30 自动：
扫描 watchlist（4 并发）→ 算市场状态 → 生成静态页 → 发布到 Pages。
扫描负责一次行情补全/收盘验证，并先刷新 3 只放量覆盖 ETF；后续市场状态、台账与复盘设置 `SUPABASE_ONLY=1`，
只读已验证的 Supabase bar，避免每个步骤重复访问行情 API。`SUPABASE_AS_OF_{A_SHARE,HK,US}`
按市场固定为信号中最常见的预测日期，后续步骤即使跨收盘也不会接纳新 bar。补数步骤仍会联网。

- 手动触发：`gh workflow run daily-signals.yml`
- 页面顶部：**Watchlist 篮子状态 + 研究建议仓位**（默认覆盖完整 watchlist，展示实际/期望成分数与数据日期；每日任务附 `execution_research`：次日开盘调仓、按换仓比例扣费、同篮子买入持有对比。另附 `research_baskets.A股宽基ETF` 独立研究仓位，不混入 watchlist。分数仓位回溯存在幸存者偏差，未含整手/容量，非收益承诺）
- 表格：按**趋势 MA50 强度**降序，含方向及其来源规则、20 日动量、主要因素；数据日期与生成时间分开展示，过期会出红字提示
- **AI 市场点评（可选）**：每次运行自动从 OpenRouter 免费模型里挑一个能用的，对当日信号做一段
  描述性总结（不预测涨跌、不给买卖建议）。无 key / 无可用模型 / 调用失败都会跳过，不阻塞报告。
  `api.json` 的 `commentary` 字段同步提供。
- **信号台账 + 实时/回放分列统计**：每日发出的观点写入 Supabase `opinions` 表（不可变、按
  `(日期, 代码, 指标)` 去重），按 指标 × 1/5/10 日 后验命中率，样本 ≥30 才公布；
  `live_indicators` 单独汇总真实发出的观点，页面命中率与重要程度只采用这一口径；
  每日任务使用 `stats --live-only`，输出 `scope="live"`，不加载或重算 replay，此时 `indicators`
  与 `live_indicators` 相同。手动运行不带该参数的 `stats` 仍会生成实时+回放的完整研究统计；
  历史回放标记 `source=replay`，不代表当日真实发过的观点。
- **昨日复盘 + 可执行模拟**：同一趟开盘前运行，先按原收盘到收盘口径评分并披露
  `emitted/scored/missing` 覆盖率；再对实时 UP 观点做次日开盘入场模拟，A 股在再下一交易日
  开盘退出（T+1），港/美股在当日收盘退出，扣除 20bp 往返假设成本。DOWN 只表示回避/减仓，
  不按做空收益计算。除均值外，同时提供每笔中位数/极值、正收益笔数，以及按信号日等权的
  平均净收益和正收益天数，避免某天信号过多或单日大涨主导结论。页面顶部「昨日复盘」卡片 + `api.json.review`。
  注意：历史表现不保证未来收益；总体或任一分市场不足 30 笔、或少于 10 个信号日时，不作为交易依据。
  API 以 `sample_ready` 表示样本量是否达标，`session_returns_positive` 表示按日均值与中位数是否同时为正，
  `research_gate_pass` 仅在两者同时满足时为真；它只是研究门槛，不是盈利保证。
- **港股开盘跳空预估**（`scripts/hk_gap.py`）：ADR 隔夜信号预测今日开盘高开/低开，
  实测命中率 ~65%（唯一 >55% 的信号）。**不可用于当日建仓**（信号在收盘后才产生），
  页面红字标明，仅供持仓参考；`api.json.hk_gap`。
- **日历 / 关键日期信号**（`scripts/calendar_signal.py`）：月末最后交易日偏涨、月初偏跌、
  长假前漂移（叠加趋势多头更强）；展示今日窗口与实测统计；`api.json.calendar`。
- **JSON API（静态，无需服务器）**：`https://stock.zkwatcher.top/api.json`
  （旧地址 `https://liudunxu.github.io/quantization/api.json` 会 301 过去）。
  与页面同源同批数据，结构 `{generated, target, regime, results}`；`results` 即表格行，
  `regime.markets` 即横幅。每行含 `bullish_details` / `bearish_details`
  （指标名 + 重要程度 高/中/低 + 一句话解释），方便非专业用户与其他应用直接使用。Pages 返回 `Access-Control-Allow-Origin: *`，浏览器可跨域直接读。
  每个交易日更新一次，适合其他应用按日拉取；要实时单股预测请用上面的 Render API。

## 配置（`configs/config.yaml`）

| 段 | 关键项 |
|------|--------|
| `data_providers.priority` | 各市场数据源优先级（自动降级） |
| `model.catboost` | iterations 500 / depth 5 / lr 0.02 / l2 7 / n_estimators 5 |
| `model.training` | forward_days 1、threshold 0.01、composite 标签权重（0.15/0.15/0.10） |
| `model.strategy` | min_samples 30、confidence_threshold 0.30 |
| `cache` | backend auto（设置 Upstash 环境变量则启用 Redis 混合缓存）、ttl_hours 24 |

`stocks.txt` 是 watchlist（代码 + 名称），页面与扫描都读它。

## 项目结构

```
├── scripts/
│   ├── predict.py               # 预测 + HTTP API + Web UI
│   ├── scan.py                  # 每日扫描 watchlist
│   ├── build_report.py          # 静态每日信号页
│   ├── market_regime.py         # 市场状态 + 建议仓位
│   └── prediction_strategies.py # 个股/市场预测策略配置
├── src/
│   ├── data_providers/          # baostock / akshare / yfinance / openbb / tushare
│   ├── features/                # 技术 / 基本面 / 市场 / 情绪 / 资金流 / alpha（200+ 维）
│   ├── models/                  # create_labels + CatBoost / LightGBM / XGBoost + 集成（已不在预测链路）
│   ├── predictors/              # EnsemblePredictor + 技术信号
│   ├── pipelines/               # 数据 / 模型流水线
│   ├── display/                 # 预测输出格式化
│   ├── notification/            # 控制台 / 文件 / webhook 通知
│   ├── utils/                   # 缓存 / 配置 / 股票信息 / 重要日期 / 策略参数
│   └── web/index.html           # 零依赖单文件 Web 页面
├── configs/config.yaml          # 全部生效参数
├── stocks.txt                   # watchlist
└── tests/
```

## 测试

```bash
uv run python -m pytest tests/ -q
uv run python -m ruff check src/ scripts/ tests/
```

## 部署

见 [RENDER_DEPLOY.md](RENDER_DEPLOY.md)（本地 / Render / GitHub Pages）。
