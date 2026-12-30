# AGENTS.md - AI Assistant Guidelines

## Project Context
- **Language**: Python 3.x（`uv run --no-sync python ...`）
- **ML Framework**: CatBoost（LightGBM / XGBoost 可选）
- **Markets**: A股 / 港股 / 美股
- **Products**: 交互应用（Render）+ 每日信号页（GitHub Pages）
- **Scope**: 只保留这两条链路及其训练/特征上下游。回测引擎、规则策略、组合账本、
  参数优化与研究脚本已移除（历史结论见 `docs/TRADING_LOGIC.md` §8）。

## Key Conventions
- Stock codes: `{code}.{exchange}`（`000001.SZ`、`0700.HK`、`AAPL`）
- Feature columns: lowercase with underscores（`ma_5`、`rsi_14`）
- 改动前先读 `docs/TRADING_LOGIC.md`（当前生效逻辑）与 `configs/config.yaml`（生效参数）
- 无未来函数：禁 `bfill`、禁全样本 rank/quantile；标签以未来收益为硬门槛

## File Organization
```
src/
├── data_providers/  # 数据获取（一个文件一个源）
├── features/        # 特征工程（一个文件一类特征）
├── models/          # create_labels + 模型训练/集成
├── predictors/      # 技术信号 + 指标说明
├── pipelines/       # 数据 / 模型流水线
├── display/         # 输出格式化
├── notification/    # 通知
├── utils/           # 缓存 / 配置 / 股票信息 / 重要日期 / 策略参数
└── web/             # 单文件 Web 页面
scripts/             # predict / scan / build_report / market_regime / prediction_strategies
supabase/            # Supabase 建表与索引 SQL
```

## Important Files
| File | Purpose |
|------|---------|
| `scripts/predict.py` | 预测 + HTTP API + Web UI |
| `scripts/scan.py` | 每日扫描 watchlist |
| `scripts/build_report.py` | 静态每日信号页（今日关注白话摘要 + 默认折叠专业区） |
| `scripts/market_regime.py` | 市场状态 + 建议仓位（等权篮子趋势风控） |
| `scripts/llm_decisions.py` | 1/5 日双期限影子概率、control/risk 固定分组台账、公告重要性与 Brier 评分 |
| `scripts/llm_context.py` | 当日事件、情绪代理、外部市场与宏观上下文（带截止时间/数据日期） |
| `scripts/llm_risk_brief.py` | 每日一次公告 × 技术形态 × 当日上下文联合风险简报（代码/引用校验，不改信号） |
| `scripts/llm_providers.py` | LLM 供应商链：MiniMax 托管 DeepSeek-Flash → DeepSeek 官方 API → OpenRouter（点评、决策与风险简报共用） |
| `scripts/ic_research.py` | 横截面 RankIC 研究（评分排序力，只读，不改发布信号） |
| `scripts/basket_definition_research.py` | 篮子口径稳健性研究（漂移 vs 再平衡等权，只读，不改发布信号） |
| `scripts/prediction_strategies.py` | 个股/市场预测策略配置 |
| `src/models/trainer.py` | `create_labels` + CatBoost 集成 |
| `src/features/combinator.py` | 特征合并（时区/后缀/防泄漏） |
| `src/utils/trading_calendar.py` | 分市场真实交易日历与最近已收盘日（`target_date` / `reference_date`，基于 `exchange-calendars`） |
| `src/data_providers/supabase_store.py` | 远端 bar/台账/快照存储（分页读取、分批写入、重试、load_snapshot 回退读） |
| `src/data_providers/api_cache.py` | Supabase `api_cache` 读穿缓存（TTL、故障降级、fetch 失败回退过期缓存） |
| `src/data_providers/cninfo_provider.py` | 免 Key 巨潮 A/H 公司公告（事件审计与点评） |
| `src/data_providers/hkma_provider.py` | 免 Key HKMA HIBOR / 银行体系流动性（研究上下文） |
| `src/data_providers/external_market_provider.py` | Yahoo 外部指数/宏观资产行情（各交易所完成交易日裁剪） |
| `src/data_providers/fred_provider.py` | 免 Key FRED 美国利率/CPI/就业现值（前向快照，非历史 vintage） |
| `src/utils/cache.py` | 特征缓存（SQLite + 可选 Redis） |
| `configs/config.yaml` | 全部生效参数 |

## Common Tasks
- **加数据源**：在 `src/data_providers/` 新建 provider → 在 `fetch_stock_data.py` 注册 →
  更新 `configs/config.yaml` 的 `data_providers.priority`。
- **加特征**：在 `src/features/` 新建/修改提取器 → 在 `combinator.py` 注册。
- **改模型参数**：改 `configs/config.yaml` 的 `model` 段 → 用 `scripts/predict.py --stock ...` 验证。
- **改每日页**：改 `scripts/build_report.py`（表格/横幅/排序）→ 本地跑一次验证。

## Testing
```bash
uv run --no-sync python -m pytest tests/ -q
uv run --no-sync python -m ruff check src/ scripts/ tests/
python scripts/predict.py --stock 000001.SZ          # 单股冒烟
python scripts/scan.py --top 5                       # 扫描冒烟
```

## Sync Rules（防文档漂移，AI/人都要遵守）
- 改交易/信号逻辑 → 同步 `docs/TRADING_LOGIC.md` 与 README「当前结论」。
- 新增/修改环境变量 → 同步 `.env.example`。
- 增删模块或目录职责变化 → 同步本文件的 File Organization / Important Files。
- 密钥只进 `.env`（已 gitignore），禁止写进代码、`configs/` 或日志。

## Definition of Done
- CI 绿（ruff + pytest）才算完成；本地等价命令见 Testing。
- 行为变更必须在 PR 描述里说明口径变化，不只写"优化"。

## Git Workflow
提交格式：`feat:` / `fix:` / `docs:` / `refactor:` / `test:` / `chore:`
提交前：跑测试 + ruff。推送用 SSH（`git push git@github.com:liudunxu/quantization.git main`，
HTTPS 无 `workflow` scope 会被拒）。

## Dependencies
`pyproject.toml` 是唯一来源（`requirements.txt` 与之镜像）。CI 使用 `uv sync`，
改动依赖后须运行 `uv lock` 同步 `uv.lock`（并一起提交）。

```bash
uv sync --extra dev --extra serve
uv sync --extra ml            # 可选: lightgbm / xgboost
uv sync --extra openbb        # 可选: OpenBB 数据源
uv sync --extra sentiment     # 可选: snownlp / jieba
```

## Support
- 当前逻辑 + 实测结论：`docs/TRADING_LOGIC.md`
- 用法：`README.md`；部署：`RENDER_DEPLOY.md`
