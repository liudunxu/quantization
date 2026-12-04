# 免费部署指南（Web 页面 + API）

系统自带一个零依赖的 Web 页面（`src/web/index.html`，由 FastAPI 直接提供，无需
Node/构建工具）：单股预测、批量扫描、置信度排序、看涨/看跌因素展示。

三种使用方式，按省事程度排序：

| 方式 | 费用 | 优点 | 缺点 |
|------|------|------|------|
| 本地运行 | 免费 | 最快、数据源最全（A股友好） | 需要自己开机 |
| Hugging Face Spaces | 免费 | 2 vCPU / 16GB 内存，不休眠，训练快 | 磁盘不持久；A股数据源在海外可能慢 |
| Render | 免费 | 配置现成（render.yaml） | 512MB 内存；15 分钟无请求休眠，冷启动 30-60 秒 |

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

## 方式二：Hugging Face Spaces（推荐免费在线）

免费 CPU 档：2 vCPU / 16GB RAM，足够 CatBoost 训练，且不像 Render 那样休眠。

1. 注册 https://huggingface.co ，**New Space** → 选 **Docker** SDK（Blank 模板）。
2. 把本仓库推送到该 Space（Space 就是一个 git 仓库）：
   ```bash
   git remote add space https://huggingface.co/spaces/<你的用户名>/<space名>
   git push space main
   ```
3. 在 Space 仓库的 `README.md` **最顶部**加上 YAML 头（或直接在 Space
   Settings 里把 SDK 设为 Docker、端口设为 8000）：
   ```yaml
   ---
   title: Stock Prediction
   emoji: 📈
   colorFrom: red
   colorTo: green
   sdk: docker
   app_port: 8000
   ---
   ```
4. 等构建完成，访问 `https://<用户名>-<space名>.hf.space` 即是页面。
5. 可选：Settings → Variables 里加 `TUSHARE_TOKEN`、`INTERNAL_API_SECRET`。

应用自动读取平台注入的 `PORT` 环境变量，无需改代码。

## 方式三：Render（已有 render.yaml）

1. 推送代码到 GitHub（含 `Dockerfile`、`render.yaml`、`.dockerignore`）。
2. https://dashboard.render.com → **New +** → **Web Service** → 连接仓库。
3. Render 自动识别 `render.yaml`（Docker / Free / 健康检查 `/health`）。
4. Environment 中按需添加：`TUSHARE_TOKEN`、`UPSTASH_REDIS_REST_URL`、
   `UPSTASH_REDIS_REST_TOKEN`、`INTERNAL_API_SECRET`。
5. 部署后访问 `https://<服务名>.onrender.com/` 即是页面。

注意：
- **冷启动**：15 分钟无请求会休眠，首次请求需 30-60 秒唤醒（页面有提示）。
- **内存**：512MB，建议只用快速模式；完整训练可能 OOM。
- **磁盘**：无持久化，重启后模型/缓存丢失（快速模式首次预测会稍慢）。

## 可选：Cloudflare Worker API 代理

`wrangler.toml` + `scripts/predict_worker.js` 提供一个带 Bearer 鉴权的边缘
API 代理（适合给外部程序调用，不是页面必需）：

```bash
# 修改 wrangler.toml 中 PREDICTION_API_URL 指向你的后端
npx wrangler deploy
```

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
