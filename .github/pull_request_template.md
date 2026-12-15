## 变更说明

<!-- 改了什么、为什么；行为/口径变更必须写清楚 -->

## 自检（CI 会跑同样的检查）

- [ ] `ruff check src/ scripts/ tests/` 与 `pytest tests/ -q` 通过
- [ ] 改了交易/信号逻辑 → 已同步 `docs/TRADING_LOGIC.md` 与 README「当前结论」
- [ ] 改了环境变量 → 已同步 `.env.example`；改了模块结构 → 已同步 `AGENTS.md`
- [ ] 无密钥/令牌入库（密钥只放 `.env`）
