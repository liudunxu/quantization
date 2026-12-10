#!/usr/bin/env python3
"""Build a static HTML signal report from scan.py JSON output.

Used by the GitHub Actions daily workflow to publish GitHub Pages.
Usage: python scripts/build_report.py signals.json output_dir/
"""

import html
import json
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.predictors.indicator_guide import IMPORTANCE_LABEL  # noqa: E402
from src.utils.stock_info import STOCK_NAMES  # noqa: E402

TEMPLATE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>每日股票信号 - {date}</title>
<meta name="description" content="开盘前预测当日涨跌方向 · 趋势 + 量化 · A股/港股/美股 · 实测命中率与每日复盘">
<meta property="og:title" content="每日股票信号">
<meta property="og:description" content="开盘前预测当日涨跌方向 · 趋势 + 量化 · 实测命中率与每日复盘">
<meta property="og:image" content="https://stock.zkwatcher.top/share.png">
<meta name="theme-color" content="#0f1419">
<meta name="color-scheme" content="dark">
<style>
  :root {{ --bg:#0f1419; --card:#1a2129; --border:#2a3441; --text:#e6e9ed;
           --muted:#8b98a5; --up:#f6465d; --down:#2ebd85; --accent:#4a9eff;
           color-scheme:dark; }}
  html {{ background:var(--bg); }}
  * {{ box-sizing:border-box; margin:0; padding:0; }}
  body {{ background:var(--bg); color:var(--text); padding:16px;
         font-family:-apple-system,"PingFang SC","Microsoft YaHei",sans-serif; }}
  .container {{ max-width:960px; margin:0 auto; }}
  h1 {{ font-size:22px; margin-bottom:4px; }}
  .sub {{ color:var(--muted); font-size:13px; margin-bottom:16px; }}
  .card {{ background:var(--card); border:1px solid var(--border);
           border-radius:12px; padding:16px; overflow-x:auto; }}
  table {{ width:100%; border-collapse:collapse; font-size:14px; }}
  th,td {{ padding:8px 10px; text-align:left; border-bottom:1px solid var(--border); }}
  th {{ color:var(--muted); font-size:12px; }}
  th[data-i] {{ cursor:pointer; user-select:none; white-space:nowrap; }}
  th[data-i]:hover {{ color:var(--text); }}
  .UP {{ color:var(--up); font-weight:600; }}
  .DOWN {{ color:var(--down); font-weight:600; }}
  .NEUTRAL {{ color:var(--muted); }}
  .name {{ white-space:nowrap; }}
  .factors {{ font-size:12px; color:var(--muted); max-width:340px; }}
  .f {{ margin:0 0 8px; }}
  .f:last-child {{ margin-bottom:0; }}
  .imp {{ display:inline-block; font-size:10px; padding:1px 5px; border-radius:4px;
          margin-right:4px; color:#fff; }}
  .imp3 {{ background:var(--accent); }}
  .imp2 {{ background:rgba(74,158,255,.25); color:var(--accent); }}
  .imp1 {{ background:rgba(139,152,165,.25); color:var(--muted); }}
  .why {{ color:var(--muted); font-size:11px; margin-top:2px; line-height:1.5; }}
  .legend {{ font-size:12px; color:var(--muted); margin:0 0 10px; line-height:2; }}
  footer {{ color:var(--muted); font-size:12px; text-align:center; margin:20px 0; }}
  footer a {{ color:var(--accent); }}
  .nav {{ display:flex; gap:8px; flex-wrap:wrap; margin:0 0 14px; }}
  .nav a {{ padding:8px 14px; border-radius:8px; border:1px solid var(--border);
            background:var(--card); color:var(--muted); text-decoration:none; font-size:13px; }}
  .nav a:hover {{ color:var(--text); border-color:var(--accent); }}
  .nav a.active {{ color:var(--text); border-color:var(--accent); }}
  /* regime banner cards (classes were referenced but never defined) */
  .grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(220px,1fr)); gap:12px; }}
  .kv {{ background:var(--bg); border-radius:8px; padding:10px 12px; }}
  .kv .k {{ color:var(--muted); font-size:12px; margin-bottom:4px; }}
  .kv.buy {{ border-left:3px solid var(--up); background:rgba(246,70,93,.08); }}
  .kv.sell {{ border-left:3px solid var(--down); background:rgba(46,189,133,.08); }}
  .kv .k.buy {{ color:var(--up); font-weight:700; }}
  .kv .k.sell {{ color:var(--down); font-weight:700; }}
  .kv .v {{ font-size:16px; font-weight:600; }}
  th:first-child, td:first-child {{ position:sticky; left:0; background:var(--card); }}
  @media (max-width:600px) {{
    body {{ padding:10px; }}
    .card {{ padding:12px; }}
    h1 {{ font-size:19px; }}
    th, td {{ padding:6px; font-size:13px; }}
    th {{ font-size:11px; }}
    .factors {{ max-width:220px; font-size:11px; }}
  }}
</style>
</head>
<body>
<div class="container">
  <h1>📈 每日股票信号</h1>
  <div class="sub" data-gen="{generated}">生成时间：{generated}（北京时间）· 预测日：{target} ·
    默认按<b>趋势MA50强度</b>排序 · 开盘前生成，基于最新收盘预测<b>当日</b>涨跌方向（可于今日开盘执行）· 仅供研究参考，不构成投资建议</div>
  <nav class="nav">
    <a class="active" href="./">每日信号</a>
    <a href="https://quantization.onrender.com/">交互应用 · 单股预测 / 批量扫描</a>
  </nav>
  {regime}
  {commentary}
  {hk_gap}
  {etf_volume}
  {calendar}
  {review}
  <div class="card">
    {table}
  </div>
  <footer>由 GitHub Actions 每日自动生成 · 点击表头排序 · 单股查询见上方「交互应用」 · <a href="api.json">JSON API</a></footer>
</div>
<script>
(function() {{
  // Warn if this report is not from today (Beijing) — the cron may have been skipped.
  const subEl = document.querySelector('.sub');
  const genDate = ((subEl && subEl.dataset.gen) || '').slice(0, 10);
  const todayBJ = new Date(Date.now() + 8 * 3600 * 1000).toISOString().slice(0, 10);
  if (genDate && genDate !== todayBJ) {{
    const w = document.createElement('div');
    w.style.cssText = 'background:#7f1d1d;color:#fecaca;padding:10px 14px;border-radius:8px;margin:0 0 12px;font-size:13px';
    w.textContent = '⚠️ 本报告生成于 ' + genDate + '，非今日数据（定时任务可能未触发，信号已过期）。';
    subEl.after(w);
  }}
  const table = document.querySelector('table');
  if (!table) return;
  const ths = table.querySelectorAll('th[data-i]');
  let sortI = 3, desc = true;  // 默认: 趋势MA50强度降序（实测比ML更准）
  function apply() {{
    const tbody = table.tBodies[0];
    const rows = Array.from(tbody.rows);
    rows.sort((a, b) => {{
      const av = a.cells[sortI].dataset.v, bv = b.cells[sortI].dataset.v;
      const an = parseFloat(av), bn = parseFloat(bv);
      const cmp = (!isNaN(an) && !isNaN(bn)) ? an - bn
        : String(av).localeCompare(String(bv), 'zh');
      return desc ? -cmp : cmp;
    }});
    rows.forEach(r => tbody.appendChild(r));
    ths.forEach(th => {{
      const i = +th.dataset.i;
      th.textContent = th.textContent.replace(/ [↑↓⇅]$/, '')
        + (i === sortI ? (desc ? ' ↓' : ' ↑') : ' ⇅');
    }});
  }}
  ths.forEach(th => th.addEventListener('click', () => {{
    const i = +th.dataset.i;
    if (i === sortI) desc = !desc;
    else {{ sortI = i; desc = ![0, 1].includes(i); }}
    apply();
  }}));
  apply();
}})();
</script>
</body>
</html>
"""


def dir_text(d):
    return {"UP": "看涨", "DOWN": "看跌", "NEUTRAL": "中性"}.get(
        (d or "NEUTRAL").upper(), d or "-"
    )


def load_rows(src):
    """Parse scan output; tolerate stray library prints around the JSON array."""
    try:
        text = Path(src).read_text(encoding="utf-8")
        try:
            rows = json.loads(text)
        except json.JSONDecodeError:
            start, end = text.find("["), text.rfind("]")
            if start == -1 or end <= start:
                raise
            rows = json.loads(text[start:end + 1])
            print("warning: extracted JSON from noisy output", file=sys.stderr)
        if isinstance(rows, dict):
            rows = rows.get("results", [])
    except Exception as e:
        print(f"warning: could not read signals ({e})", file=sys.stderr)
        rows = []
    return [r for r in rows if isinstance(r, dict) and "error" not in r]


def importance_tier(signal_stats, key, fallback):
    """Measured 1-day hit rate decides the tier once there are >=30 samples.

    >=55% high, 50-55% mid, <50% low. Below the sample gate, fall back to the
    heuristic in indicator_guide (and the caller marks it as such).
    """
    h1 = (((signal_stats or {}).get("indicators") or {}).get(key or "") or {}).get("h1") or {}
    rate = h1.get("hit_rate")
    if rate is None:
        return fallback, False
    return (3 if rate >= 0.55 else 2 if rate >= 0.50 else 1), True


def hit_rate_str(signal_stats, key):
    """Measured 1-day hit rate for an indicator; counts only below the sample gate."""
    entry = ((signal_stats or {}).get("indicators") or {}).get(key or "")
    h1 = (entry or {}).get("h1") or {}
    n = h1.get("n", 0)
    if not n:
        return ""
    rate = h1.get("hit_rate")
    if rate is None:
        return f"<div class='why'>实测样本 {n}（不足 30，暂不给命中率）</div>"
    return f"<div class='why'>实测 1 日命中率 {rate:.0%}（n={n}）</div>"


def calendar_card(payload):
    if not payload:
        return ""
    t = payload.get("today") or {}
    tags = []
    if t.get("month_end"):
        tags.append("<b class='UP'>月末最后交易日</b>")
    if t.get("month_start"):
        tags.append("<b class='DOWN'>月初（历史偏跌）</b>")
    if t.get("pre_holiday"):
        tags.append("<b class='UP'>节前 5 日</b>")
    if t.get("post_holiday"):
        tags.append("<b class='UP'>节后 10 日</b>")
    if t.get("month"):
        tags.append(f"<span style='color:var(--muted)'>{t['month']} 月</span>")
    today_str = "、".join(tags) if tags else "无特殊日历窗口"
    rows = "".join(
        f"<tr><td>{label}</td><td>{s['p_up']:.0%}</td><td>{s['mean_bp']:+.0f}bp</td>"
        f"<td>{s['n']}</td></tr>"
        for key, label in (("month_end", "月末最后交易日"), ("month_start", "月初"),
                           ("pre_holiday", "节前 5 日"),
                           ("pre_holiday_uptrend", "节前 + 趋势多头"),
                           ("post_holiday", "节后 10 日"),
                           ("this_month", f"当月（{t.get('month', '-')} 月）"))
        for s in [payload.get("stats", {}).get(key)] if s
    )
    return (
        "<div class='card' style='margin-bottom:16px'>"
        f"<div style='font-size:13px;color:var(--muted);margin-bottom:6px'>"
        f"日历 / 关键日期信号 · 今日（{t.get('date', '-')}）：{today_str}</div>"
        f"<div style='font-size:12px;color:var(--muted);margin-bottom:8px'>{html.escape(payload.get('caveat', ''))}</div>"
        "<table><thead><tr><th>窗口</th><th>次日上涨概率</th><th>次日均值</th><th>样本</th></tr></thead>"
        f"<tbody>{rows}</tbody></table></div>"
    )


def etf_volume_card(payload):
    if not payload or not payload.get("rows"):
        return ""
    rows = "".join(
        f"<tr><td>{r['code']}</td><td>{html.escape(r['name'])}</td>"
        f"<td>{r['vol_ratio_today']:.2f}</td>"
        f"<td class='{'UP' if r['triggered_today'] else 'NEUTRAL'}'>"
        f"{'放量触发' if r['triggered_today'] else '未触发'}</td>"
        f"<td>{r['p_up']:.0%}</td><td>{r['mean_bp']:+.0f}bp</td>"
        f"<td>{r['strategy_cagr']:+.1%} / {r['strategy_sharpe']:.2f}</td></tr>"
        for r in payload["rows"]
    )
    return (
        "<div class='card' style='margin-bottom:16px'>"
        f"<div style='font-size:13px;color:var(--muted);margin-bottom:6px'>"
        f"权益 ETF 放量信号（量比 &gt;{payload['threshold']:.0f}）· 放量日次日上涨概率与均值 · "
        f"策略为「放量日持仓/平日空仓」，已扣 {payload['cost']:.1%}/次 成本</div>"
        f"<div style='font-size:12px;color:var(--muted);margin-bottom:8px'>{html.escape(payload['caveat'])}</div>"
        "<table><thead><tr><th>代码</th><th>名称</th><th>今日量比</th><th>今日信号</th>"
        "<th>放量日次日P(涨)</th><th>次日均值</th><th>策略年化/Sharpe</th></tr></thead>"
        f"<tbody>{rows}</tbody></table></div>"
    )


def hk_gap_card(payload):
    if not payload or not payload.get("rows"):
        return ""
    rows = "".join(
        f"<tr><td>{r['code']}</td><td>{html.escape(r['name'])}</td>"
        f"<td class='{'UP' if r['adr_ret'] > 0 else 'DOWN'}'>{r['adr_ret']:+.2%}</td>"
        f"<td class='{'UP' if r['direction'] > 0 else 'DOWN'}'>"
        f"{'高开' if r['direction'] > 0 else '低开'}</td>"
        f"<td>{r['hit_rate']:.0%}</td></tr>"
        for r in payload["rows"][:8]
    )
    rate = payload.get("hit_rate")
    rate_str = f"{rate:.0%}（n={payload['n']}）" if rate is not None else "样本不足"
    return (
        "<div class='card' style='margin-bottom:16px'>"
        f"<div style='font-size:13px;color:var(--muted);margin-bottom:6px'>"
        f"港股今日开盘跳空方向预估 · ADR 隔夜信号 · 实测命中率 {rate_str}</div>"
        f"<div style='font-size:12px;color:var(--up);margin-bottom:8px'>{html.escape(payload['caveat'])}</div>"
        "<table><thead><tr><th>代码</th><th>名称</th><th>ADR 隔夜</th><th>预估开盘</th><th>实测命中率</th></tr></thead>"
        f"<tbody>{rows}</tbody></table></div>"
    )


def review_card(payload):
    r = (payload or {}).get("review")
    if not r:
        return ""
    rows = "".join(
        f"<tr><td>{x['code']}</td><td class='name'>{html.escape(STOCK_NAMES.get(x['code'], ''))}</td>"
        f"<td class='{'UP' if x['predicted'] > 0 else 'DOWN'}'>"
        f"{'看涨' if x['predicted'] > 0 else '看跌'}</td>"
        f"<td class='{'UP' if x['actual'] > 0 else 'DOWN'}'>{x['actual']:+.2%}</td>"
        f"<td>{'✓' if x['hit'] else '✗'}</td></tr>"
        for x in r["rows"][:8]
    )
    return (
        "<div class='card' style='margin-bottom:16px'>"
        f"<div style='font-size:13px;color:var(--muted);margin-bottom:8px'>"
        f"昨日复盘 · {r['date']} 的趋势方向 vs 当日实际涨跌："
        f"{r['hits']}/{r['n']} 命中（{r['hit_rate']:.0%}）· 仅方向判断，不含成本</div>"
        "<table><thead><tr><th>代码</th><th>名称</th><th>预测</th><th>实际</th><th>命中</th></tr></thead>"
        f"<tbody>{rows}</tbody></table>"
        "<div style='font-size:12px;color:var(--muted);margin-top:6px'>按实际涨跌升序，展示前 8 只</div></div>"
    )


def high_prob_day_note(etf_volume, calendar):
    """Days whose measured conditional hit rate exceeds 55% (market-level tilt).

    These are the only conditions in the project that measured above coin-flip
    for next-day direction; flagging them is the honest way to raise usable
    accuracy rather than adding more indicators.
    """
    tags = []
    for r in (etf_volume or {}).get("rows", []):
        if r.get("triggered_today"):
            tags.append(f"{r['name']}放量日（次日上涨 {r['p_up']:.0%}）")
    t = (calendar or {}).get("today") or {}
    if t.get("month_end"):
        tags.append("月末最后交易日（历史偏涨）")
    if t.get("pre_holiday"):
        tags.append("节前窗口（历史偏涨）")
    if not tags:
        return ""
    return ("<div class='legend'>高胜率日提示：" + "、".join(tags) +
            "。这些窗口实测次日上涨概率 >55%，其余日子方向信号仅 ~52%，宜降低操作频率。</div>")


def top_picks_card(rows):
    """1-2 buys and 1-2 sells for today, ranked by measured reliability.

    Reliability comes from the per-stock rule's measured 1-day hit rate, trend
    gap and 20d momentum. These are suggestions at the measured ~52% baseline,
    not guarantees.
    """
    ups = [r for r in rows if (r.get("direction") or "").upper() == "UP"
           and r.get("trend_ma50") == "up"]
    downs = [r for r in rows if (r.get("direction") or "").upper() == "DOWN"
             and r.get("trend_ma50") == "down"]

    def rel(r):
        h = r.get("rule_hit_rate")
        return h if h is not None else 0.5

    def score_up(r):
        return rel(r) + (r.get("trend_gap") or 0) + (r.get("momentum_20d") or 0)

    def score_down(r):
        return rel(r) + abs(r.get("trend_gap") or 0) + abs(r.get("momentum_20d") or 0)

    ups.sort(key=score_up, reverse=True)
    downs.sort(key=score_down, reverse=True)

    def fmt(r, side):
        det = (r.get("bullish_details") if side == "buy" else r.get("bearish_details")) or []
        why = "；".join(f["text"] for f in det[:2]) or "无"
        hit = r.get("rule_hit_rate")
        hit_str = f"该股实测 {hit:.0%}" if hit is not None else "样本不足"
        gap = r.get("trend_gap")
        mom = r.get("momentum_20d")
        gap_str = f"MA50 {gap:+.1%}" if gap is not None else "-"
        mom_str = f"20日动量 {mom:+.1%}" if mom is not None else "-"
        return (f"<div class='kv {side}'><div class='k {side}'>{side} · {r['stock_code']} "
                f"{html.escape(r.get('stock_name', ''))}</div>"
                f"<div class='v'>{gap_str} · {mom_str} · {hit_str}</div>"
                f"<div class='why'>原因：{html.escape(why)}</div></div>")

    cards = [fmt(r, "buy") for r in ups[:2]] + [fmt(r, "sell") for r in downs[:2]]
    if not cards:
        return ""
    return (
        "<div class='card' style='margin-bottom:16px'>"
        "<div style='font-size:13px;color:var(--muted);margin-bottom:8px'>"
        "今日操作参考（按方向 + 实测命中率 + 趋势强度排序 · 仅供研究，非投资建议）</div>"
        "<div class='grid'>" + "".join(cards) + "</div></div>"
    )


def commentary_card(c):
    if not c or not c.get("text"):
        return ""
    model = html.escape(str(c.get("model", "")))
    text = html.escape(str(c["text"])).replace("\n", "<br>")
    return (
        "<div class='card' style='margin-bottom:16px'>"
        "<div style='font-size:13px;color:var(--muted);margin-bottom:8px'>"
        f"AI 市场点评 · 模型 {model} · AI 生成，仅供阅读，不构成投资建议</div>"
        f"<div style='font-size:14px;line-height:1.7'>{text}</div></div>"
    )


def build(rows, generated, target, regime=None, commentary=None, signal_stats=None,
          review=None, hk_gap=None, etf_volume=None, reference=None, calendar=None):
    if not rows:
        table = '<p style="color:var(--muted)">今日无信号（扫描失败或全部为中性）。</p>'
    else:
        rows = sorted(rows, key=lambda r: (r.get("trend_gap") if r.get("trend_gap") is not None else -999), reverse=True)
        body = []
        for r in rows:
            d = (r.get("direction") or "NEUTRAL").upper()
            det = (r.get("bullish_details") if d == "UP"
                   else r.get("bearish_details")) or []
            if det:
                parts = []
                for f in det[:2]:
                    tier, measured = importance_tier(signal_stats, f.get("key"),
                                                     f.get("importance", 1))
                    mark = "" if measured else "（启发式）"
                    parts.append(
                        f"<div class='f'><span class='imp imp{tier}'>"
                        f"{IMPORTANCE_LABEL.get(tier, '低')}</span>{mark}{f['text']}"
                        f"{hit_rate_str(signal_stats, f.get('key'))}"
                        f"<div class='why'>{f.get('why', '')}</div></div>"
                    )
                factors = "".join(parts)
            else:
                factors = "；".join((r.get("bullish_factors") or [])[:2]) if d == "UP" \
                    else "；".join((r.get("bearish_factors") or [])[:2])
            code, name = r.get("stock_code", ""), r.get("stock_name", "")
            direction = "看涨" if (r.get("direction") or "").upper() == "UP" else (
                "看跌" if (r.get("direction") or "").upper() == "DOWN" else "中性")
            # data-source lag: anchor to the freshest bar any source returned
            pd_ = r.get("prediction_date") or ""
            stale = "（滞后）" if reference and pd_ and pd_ < reference else ""
            gap = r.get("trend_gap")
            trend = r.get("trend_ma50")
            if gap is not None:
                trend_str = f"{'站上' if trend == 'up' else '跌破'} {gap * 100:+.1f}%"
                trend_cls = "UP" if trend == "up" else "DOWN"
                trend_v = gap
            else:
                trend_str, trend_cls, trend_v = "-", "NEUTRAL", -999
            m20 = r.get("momentum_20d")
            hit = r.get("rule_hit_rate")
            hit_str = f"{hit:.0%}" if hit is not None else "-"
            m20_str = f"{m20 * 100:+.1f}%" if m20 is not None else "-"
            m20_cls = "UP" if (m20 or 0) > 0 else "DOWN"
            m20_v = m20 if m20 is not None else -999
            body.append(
                f"<tr><td data-v='{code}'>{code}</td>"
                f"<td data-v='{name}' class='name'>{name}{stale}</td>"
                f"<td data-v='{d}' class='{d}'>{direction}</td>"
                f"<td data-v='{trend_v}' class='{trend_cls}'>{trend_str}</td>"
                f"<td data-v='{m20_v}' class='{m20_cls}'>{m20_str}</td>"
                f"<td data-v='{hit if hit is not None else -1}'>{hit_str}</td>"
                f"<td class='factors'>{factors}</td></tr>"
            )
        table = (
            "<div class='legend'>因素重要程度："
            "<span class='imp imp3'>高</span>1 日命中率 ≥55%　"
            "<span class='imp imp2'>中</span>50–55%　"
            "<span class='imp imp1'>低</span>&lt;50%　"
            "（样本 ≥30 时按实测分档；不足则标「启发式」，按 趋势/确认/震荡 分类）</div>"
            "<div class='legend'>个股方向以<b>趋势（价格 vs MA50）</b>为主：实测 1 日命中率约 52%，"
            "仅略高于随机；<b>ML 方向约 50%</b>（≈抛硬币），信号一致或高置信筛选也未能稳定提高命中率，"
            "故仅作参考。请勿把「置信度」当作上涨概率。</div>"
            "<div class='legend'>「该股实测」= 该股自选规则在历史前 60% 的 1 日命中率（样本外优于统一 MA50 约 1–1.5pp，覆盖率随之下降），"
            "命中率低的行可减少参考。</div>"
            "<div class='legend'>「实测 1 日命中率」= 该指标历史信号方向与次日涨跌一致的比例，"
            "来自持久化信号台账（样本 ≥30 才显示命中率）。"
            "标「滞后」的行数据未更新到最新收盘，其预测日早于基准，不作为当日参考。</div>"
            "<table><thead><tr>"
            "<th data-i='0'>代码</th><th data-i='1'>名称</th><th data-i='2'>方向</th>"
            "<th data-i='3'>趋势方向（vs MA50）</th><th data-i='4'>20日动量</th>"
            "<th data-i='5'>该股实测</th>"
            "<th>主要因素</th>"
            "</tr></thead><tbody>" + "".join(body) + "</tbody></table>"
        )
    return TEMPLATE.format(date=generated[:10], generated=generated,
                           target=target or "-", table=table,
                           regime="",  # per-stock page: hide the exposure strip
                           commentary=top_picks_card(rows) + commentary_card(commentary)
                           + high_prob_day_note(etf_volume, calendar),
                           review=review_card(review),
                           hk_gap=hk_gap_card(hk_gap),
                           etf_volume=etf_volume_card(etf_volume),
                           calendar=calendar_card(calendar))


def main():
    if len(sys.argv) < 3:
        print("Usage: build_report.py signals.json output_dir/")
        sys.exit(1)
    src, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
    rows = load_rows(src)

    cst = timezone(timedelta(hours=8))
    now = datetime.now(cst)
    generated = now.strftime("%Y-%m-%d %H:%M")
    # Data-driven anchor: the freshest bar any source returned. Clock-independent
    # (CI runner clocks can skew); pre-open runs all agree on yesterday's close.
    reference = max((r.get("prediction_date", "") for r in rows), default="")
    import pandas as pd
    target = ((pd.Timestamp(reference) + pd.tseries.offsets.BDay(1)).strftime("%Y-%m-%d")
              if reference else "")

    out_dir.mkdir(parents=True, exist_ok=True)
    regime = None
    if len(sys.argv) >= 4:
        try:
            regime = json.loads(Path(sys.argv[3]).read_text(encoding="utf-8"))
        except Exception as e:
            print(f"warning: could not read regime ({e})", file=sys.stderr)
    commentary = None
    if len(sys.argv) >= 5:
        try:
            commentary = json.loads(Path(sys.argv[4]).read_text(encoding="utf-8"))
        except Exception as e:
            print(f"warning: could not read commentary ({e})", file=sys.stderr)
    signal_stats = None
    if len(sys.argv) >= 6:
        try:
            signal_stats = json.loads(Path(sys.argv[5]).read_text(encoding="utf-8"))
        except Exception as e:
            print(f"warning: could not read signal stats ({e})", file=sys.stderr)
    review = None
    if len(sys.argv) >= 7:
        try:
            review = json.loads(Path(sys.argv[6]).read_text(encoding="utf-8"))
        except Exception as e:
            print(f"warning: could not read review ({e})", file=sys.stderr)
    hk_gap = None
    if len(sys.argv) >= 8:
        try:
            hk_gap = json.loads(Path(sys.argv[7]).read_text(encoding="utf-8"))
        except Exception as e:
            print(f"warning: could not read hk gap ({e})", file=sys.stderr)
    etf_volume = None
    if len(sys.argv) >= 9:
        try:
            etf_volume = json.loads(Path(sys.argv[8]).read_text(encoding="utf-8"))
        except Exception as e:
            print(f"warning: could not read etf volume ({e})", file=sys.stderr)
    calendar = None
    if len(sys.argv) >= 10:
        try:
            calendar = json.loads(Path(sys.argv[9]).read_text(encoding="utf-8"))
        except Exception as e:
            print(f"warning: could not read calendar ({e})", file=sys.stderr)
    (out_dir / "index.html").write_text(
        build(rows, generated, target, regime, commentary, signal_stats, review,
              hk_gap, etf_volume, reference, calendar),
        encoding="utf-8"
    )
    share = Path(__file__).parent.parent / "assets" / "share.png"
    if share.exists():  # dark share card so WeChat previews are not a white box
        (out_dir / "share.png").write_bytes(share.read_bytes())
    # Machine-readable twin of the page. Pages sends Access-Control-Allow-Origin: *,
    # so other apps (including browser JS) can GET this cross-origin.
    (out_dir / "api.json").write_text(
        json.dumps({"generated": generated, "target": target,
                    "regime": regime, "commentary": commentary,
                    "signal_stats": signal_stats,
                    "review": (review or {}).get("review"),
                    "hk_gap": hk_gap, "etf_volume": etf_volume,
                    "calendar": calendar,
                    "results": rows}, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"Report written: {out_dir / 'index.html'} ({len(rows)} signals) + api.json")
    if os.environ.get("SUPABASE_URL") and os.environ.get("SUPABASE_KEY"):
        from src.data_providers.supabase_store import save_snapshot
        day = generated[:10]
        for kind, payload in (("regime", regime), ("commentary", commentary),
                              ("signal_stats", signal_stats), ("review", review),
                              ("hk_gap", hk_gap), ("etf_volume", etf_volume),
                              ("calendar", calendar)):
            try:
                save_snapshot(kind, payload, date=day)
            except Exception as e:
                print(f"warning: snapshot {kind} failed: {e}", file=sys.stderr)


if __name__ == "__main__":
    main()
