# 免费部署指南（Web 页面 + API + 每日信号）

系统自带一个零依赖的 Web 页面（`src/web/index.html`，由 FastAPI 直接提供，无需
Node/构建工具）：单股预测、批量扫描、置信度排序、看涨/看跌因素展示。

| 方式 | 费用 | 优点 | 缺点 |
|------|------|------|------|
| 本地运行 | 免费 | 最快、数据源最全（A股友好） | 需要自己开机 |
| GitHub Pages 每日信号 | 免费 | 零服务器、零冷启动、全自动 | 只有每日信号，不能交互查询 |
| Render | 免费 | 交互式页面+API，配置现成 | 512MB 内存；15 分钟无请求休眠 |

> ⚠️ 数据源提示：akshare/baostock（A股）从海外服务器访问可能不稳定；
> 港股/美股走 yfinance 全球可用。主打 A股建议本地运行或国内服务器。

---

## 方式一：本地运行（最简单）

```bash
uv sync --extra dev --extra serve     # 或 pip install -r requirements.txt fastapi uvicorn
uv run python scripts/predict.py --serve
# 浏览器打开 http://localhost:8000/
```

页面功能：
- **单股预测**：输入代码（0700.HK / 600036.SH / AAPL），快速模式秒级返回；
  完整模式重新训练模型（1-2 分钟）。
- **批量扫描**：一次扫描多只股票，按置信度排序，点击行查看明细。
  （前端自动分块请求，避免服务端超时。）

## 方式二：GitHub Pages 每日信号（全自动，已配置）

`.github/workflows/daily-signals.yml` 每个交易日北京时间 06:30 自动：
训练模型 → 扫描 watchlist → 算市场状态 → 生成静态信号页 → 发布到 GitHub Pages。

- 页面地址：https://liudunxu.github.io/quantization/
- 手动触发：`gh workflow run daily-signals.yml`
- 公开仓库 Actions 分钟数免费；无需任何服务器
- 注意：GitHub  runners 在海外，A股数据源可能部分失败（港股/美股正常）

## 方式三：Render（交互式页面，免费）

1. 推送代码到 GitHub（含 `Dockerfile`、`render.yaml`、`.dockerignore`）。
2. https://dashboard.render.com → 用 GitHub 登录（免费计划无需信用卡）→
   **New +** → **Web Service** → 连接本仓库。
3. Render 自动识别 `render.yaml`（Docker / Free / 健康检查 `/health`）。
4. Environment 中按需添加：`TUSHARE_TOKEN`、`UPSTASH_REDIS_REST_URL`、
   `UPSTASH_REDIS_REST_TOKEN`（`render.yaml` 已声明）；`INTERNAL_API_SECRET` 需手动添加。
5. 部署后访问 https://quantization.onrender.com/ 即是页面。

注意：
- **冷启动**：15 分钟无请求会休眠，首次请求需 30-60 秒唤醒（页面有提示）。
- **内存**：512MB，建议只用快速模式；完整训练可能 OOM。
- **磁盘**：无持久化，重启后模型/缓存丢失（快速模式首次预测会稍慢）。

## 每日报告看门狗（防止 GitHub cron 漏触发）

GitHub 的 `schedule` 可能延迟或静默漏跑。Render 应用内置了备用触发器：每个工作日
北京时间 06:40 检查今日报告，缺失时调用 `daily-signals.yml` 的 dispatch API。

1. 在 GitHub 创建 fine-grained PAT，仅授予本仓库 **Actions: write**，不要提交到代码库。
2. Render 服务 → **Environment** → 添加 `GITHUB_TOKEN=<该 PAT>`，然后重启服务。
3. 用 `curl https://quantization.onrender.com/health` 检查，确认返回
   `"watchdog_armed": true`；未配置时为 `false`，备用触发器不会运行。

## 安全

- 页面本身公开；设置环境变量 `INTERNAL_API_SECRET` 后，所有预测 API 需要
  `X-Internal-Auth` 头——页面"高级设置"里可填密钥（存浏览器 localStorage）。
- 不设置密钥则 API 公开可用，适合个人自用；公开分享前建议设置。

## 验证

```bash
curl http://localhost:8000/health
curl "http://localhost:8000/predict/quick?stock=0700.HK"
# 页面
open http://localhost:8000/
```
