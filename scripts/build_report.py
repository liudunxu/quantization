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
from urllib.parse import quote

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.predictors.indicator_guide import IMPORTANCE_LABEL  # noqa: E402
from src.utils.stock_info import STOCK_NAMES  # noqa: E402

TEMPLATE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>每日股票信号 - {date}</title>
<meta name="description" content="收盘到收盘方向研究 · 趋势 + 量化 · A股/港股/美股 · 实时与回放统计分列 · 未证明扣费后正收益">
<meta property="og:title" content="每日股票信号">
<meta property="og:description" content="收盘到收盘方向研究 · 趋势 + 量化 · 实时与回放统计分列 · 未证明扣费后正收益">
<meta property="og:image" content="https://stock.zkwatcher.top/share.png">
<meta name="theme-color" content="#0f1419">
<meta name="color-scheme" content="dark">
<style>
  :root {{ --bg:#0f1419; --card:#1a2129; --border:#2a3441; --text:#e6e9ed;
           --muted:#8b98a5; --up:#f6465d; --down:#2ebd85; --accent:#4a9eff;
           --warn:#f0b90b; color-scheme:dark; }}
  html {{ background:var(--bg); scroll-padding-top:76px; }}
  * {{ box-sizing:border-box; margin:0; padding:0; }}
  body {{ background:var(--bg); color:var(--text); padding:16px; line-height:1.5;
         font-family:-apple-system,"PingFang SC","Microsoft YaHei",sans-serif; }}
  a {{ color:var(--accent); }}
  a:focus-visible, button:focus-visible, input:focus-visible, select:focus-visible,
  summary:focus-visible {{ outline:2px solid var(--accent); outline-offset:3px; }}
  .skip-link {{ position:absolute; left:-9999px; top:8px; background:var(--card); padding:10px; }}
  .skip-link:focus {{ left:8px; z-index:100; }}
  .container {{ max-width:1180px; margin:0 auto; }}
  h1 {{ font-size:22px; margin-bottom:4px; }}
  .sub {{ color:var(--muted); font-size:13px; margin-bottom:16px; line-height:1.7; }}
  .card {{ background:var(--card); border:1px solid var(--border);
           border-radius:12px; padding:16px; overflow-x:auto; }}
  table {{ width:100%; border-collapse:collapse; font-size:14px; }}
  th,td {{ padding:8px 10px; text-align:left; border-bottom:1px solid var(--border); }}
  th {{ color:var(--muted); font-size:12px; white-space:nowrap; }}
  .sort-button {{ min-height:44px; border:0; background:transparent; color:inherit;
                  font:inherit; cursor:pointer; padding:0; white-space:nowrap; }}
  .sort-button:hover {{ color:var(--text); }}
  .sort-icon {{ display:inline-block; min-width:14px; color:var(--muted); }}
  .UP {{ color:var(--up); font-weight:600; }}
  .DOWN {{ color:var(--down); font-weight:600; }}
  .NEUTRAL {{ color:var(--muted); }}
  .name {{ white-space:nowrap; }}
  .stock-link {{ color:var(--text); text-decoration:none; }}
  .stock-link:hover {{ color:var(--accent); text-decoration:underline; }}
  .factors {{ font-size:12px; color:var(--muted); max-width:380px; }}
  .f {{ margin:0 0 8px; }}
  .f:last-child {{ margin-bottom:0; }}
  .imp {{ display:inline-block; font-size:10px; padding:1px 5px; border-radius:4px;
          margin-right:4px; color:#fff; white-space:nowrap; }}
  .imp3 {{ background:var(--accent); }}
  .imp2 {{ background:rgba(74,158,255,.25); color:var(--accent); }}
  .imp1 {{ background:rgba(139,152,165,.25); color:var(--muted); }}
  .tier-hot {{ background:var(--up); }}
  .tier-warm {{ background:rgba(74,158,255,.25); color:var(--accent); }}
  .tier-wait {{ background:rgba(139,152,165,.25); color:var(--muted); }}
  .tier-risk {{ background:rgba(240,185,11,.25); color:var(--warn); }}
  .focus-meta {{ display:flex; flex-wrap:wrap; gap:6px; margin:10px 0 2px; }}
  .focus-meta span {{ border:1px solid var(--border); border-radius:999px; padding:3px 9px;
                      color:var(--muted); font-size:11px; }}
  .focus-item {{ margin:0 0 10px; font-size:14px; }}
  .focus-item:last-child {{ margin-bottom:0; }}
  .focus-risk {{ margin:10px 0; font-size:13px; line-height:1.7; }}
  .risk-group {{ display:grid; grid-template-columns:132px 1fr; gap:8px; margin:6px 0; }}
  .risk-group .imp {{ align-self:start; justify-self:start; margin-top:2px; }}
  .risk-stocks {{ min-width:0; }}
  #pro-section {{ margin-bottom:16px; }}
  #pro-section > summary {{ cursor:pointer; font-size:14px; color:var(--muted);
                            min-height:44px; display:flex; align-items:center;
                            padding:12px 16px; background:var(--card);
                            border:1px solid var(--border); border-radius:12px; }}
  #pro-section > summary:hover {{ color:var(--text); border-color:var(--accent); }}
  #pro-section[open] > summary {{ margin-bottom:12px; }}
  .section-nav {{ position:sticky; top:0; z-index:20; display:flex; gap:8px;
                  overflow-x:auto; padding:8px 0; margin-bottom:12px; background:var(--bg); }}
  .section-nav a {{ flex:0 0 auto; min-height:44px; display:flex; align-items:center;
                    padding:8px 14px; border:1px solid var(--border); border-radius:8px;
                    color:var(--muted); text-decoration:none; font-size:13px; }}
  .section-nav a.active {{ color:var(--text); border-color:var(--accent); background:var(--card); }}
  .pro-panel {{ display:none; }}
  .pro-panel.active {{ display:block; }}
  .why {{ color:var(--muted); font-size:11px; margin-top:2px; line-height:1.5; }}
  .legend {{ font-size:12px; color:var(--muted); margin:0 0 10px; line-height:2; }}
  .signal-toolbar {{ display:grid; grid-template-columns:minmax(220px,2fr) repeat(3,minmax(130px,1fr)) auto;
                     gap:10px; align-items:end; margin-bottom:12px; }}
  .filter-field {{ min-width:0; }}
  .filter-field label {{ display:block; color:var(--muted); font-size:11px; margin-bottom:4px; }}
  .filter-field input, .filter-field select {{ width:100%; min-height:44px; border:1px solid var(--border);
      border-radius:8px; background:var(--bg); color:var(--text); padding:8px 10px; font-size:13px; }}
  .reset-button {{ min-height:44px; border:1px solid var(--border); border-radius:8px;
                   background:var(--bg); color:var(--muted); padding:8px 12px; cursor:pointer; }}
  .reset-button:hover {{ color:var(--text); border-color:var(--accent); }}
  .filter-status {{ color:var(--muted); font-size:12px; margin-bottom:10px; }}
  .signal-row[hidden] {{ display:none !important; }}
  .no-results {{ padding:24px 8px; text-align:center; color:var(--muted); }}
  .table-hint {{ display:none; }}
  footer {{ color:var(--muted); font-size:12px; text-align:center; margin:20px 0; }}
  footer a {{ color:var(--accent); }}
  .nav {{ display:flex; gap:8px; flex-wrap:wrap; margin:0 0 14px; }}
  .nav a {{ min-height:44px; display:flex; align-items:center; padding:8px 14px;
            border-radius:8px; border:1px solid var(--border);
            background:var(--card); color:var(--muted); text-decoration:none; font-size:13px; }}
  .nav a:hover {{ color:var(--text); border-color:var(--accent); }}
  .nav a.active {{ color:var(--text); border-color:var(--accent); }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(220px,1fr)); gap:12px; }}
  .kv {{ background:var(--bg); border-radius:8px; padding:10px 12px; }}
  .kv .k {{ color:var(--muted); font-size:12px; margin-bottom:4px; }}
  .kv .v {{ font-size:16px; font-weight:600; }}
  th:first-child, td:first-child {{ position:sticky; left:0; background:var(--card); }}
  @media (max-width:760px) {{
    .signal-toolbar {{ grid-template-columns:1fr 1fr; }}
    .filter-search {{ grid-column:1 / -1; }}
    .reset-button {{ align-self:end; }}
  }}
  @media (max-width:600px) {{
    body {{ padding:10px; }}
    .card {{ padding:12px; }}
    h1 {{ font-size:19px; }}
    th, td {{ padding:6px; font-size:13px; }}
    th {{ font-size:11px; }}
    .risk-group {{ grid-template-columns:1fr; gap:2px; }}
    #signals-panel .card {{ overflow:visible; }}
    #signals {{ display:block; }}
    #signals thead {{ display:none; }}
    #signals tbody {{ display:block; }}
    #signals tr.signal-row {{ display:grid; grid-template-columns:1fr auto; gap:4px 12px;
                              padding:14px 0; border-bottom:1px solid var(--border); }}
    #signals td {{ position:static; background:transparent; border:0; padding:0;
                   white-space:normal; }}
    #signals td:nth-child(1) {{ grid-column:1; grid-row:1; color:var(--muted); font-size:11px; }}
    #signals td:nth-child(2) {{ grid-column:1; grid-row:2; font-size:16px; font-weight:600; }}
    #signals td:nth-child(3) {{ grid-column:2; grid-row:1 / 3; text-align:right; align-self:start; }}
    #signals td:nth-child(4) {{ grid-column:1; grid-row:3; }}
    #signals td:nth-child(5) {{ grid-column:2; grid-row:3; text-align:right; }}
    #signals td:nth-child(6) {{ grid-column:1 / -1; grid-row:4; margin-top:6px; }}
    #signals td[data-label]::before {{ content:attr(data-label) " "; color:var(--muted);
                                       font-size:11px; font-weight:400; }}
    #signals .factors {{ max-width:none; font-size:12px; }}
    #signals .name {{ white-space:normal; }}
    .table-hint {{ display:block; }}
  }}
</style>
</head>
<body>
<a class="skip-link" href="#overview-panel" data-open-pro>跳到专业研究内容</a>
<div class="container">
  <h1>每日股票信号</h1>
  <div class="sub" data-gen="{generated}" data-ref="{reference}">生成时间：{generated}（北京时间）· 数据日期：{reference} · 预测日：{target} ·
    每天收盘后更新 · 仅供研究，不构成投资建议</div>
  <nav class="nav" aria-label="产品导航">
    <a class="active" href="./" aria-current="page">每日信号</a>
    <a href="https://quantization.onrender.com/">交互应用 · 单股预测 / 批量扫描</a>
  </nav>
  {stale_banner}
  {focus}
  <details id='pro-section'>
  <summary><span id='pro-summary-label'>专业研究区（市场 · 信号 · 风险事件 · AI · 复盘）· 点击展开</span></summary>
  <div class='legend' style='margin:0 0 12px'>默认按<b>趋势MA50强度</b>排序 · 基于最新收盘研究<b>预测日</b>的收盘到收盘方向；
    开盘跳空无法由事后入场获得，A股新买入还受 T+1 限制 · 当前未证明扣费后具有正收益，不构成投资建议</div>
  <nav class='section-nav' aria-label='专业研究分区'>
    <a href='#overview-panel' data-panel='overview-panel' class='active' aria-current='true'>市场总览</a>
    <a href='#signals-panel' data-panel='signals-panel'>全部信号</a>
    <a href='#events-panel' data-panel='events-panel'>风险与事件</a>
    <a href='#ai-panel' data-panel='ai-panel'>AI 研究</a>
    <a href='#review-panel' data-panel='review-panel'>历史复盘</a>
  </nav>
  <section id='overview-panel' class='pro-panel active' aria-label='市场总览'>
    {regime}
    {hk_gap}
    {etf_volume}
  </section>
  <section id='signals-panel' class='pro-panel' aria-label='全部信号'>
    <div class="card">{table}</div>
  </section>
  <section id='events-panel' class='pro-panel' aria-label='风险与事件'>
    {market_context}
    {calendar}
  </section>
  <section id='ai-panel' class='pro-panel' aria-label='AI 研究'>
    {commentary}
    {decision_research}
  </section>
  <section id='review-panel' class='pro-panel' aria-label='历史复盘'>
    {review}
  </section>
  </details>
  <footer>由 GitHub Actions 每日自动生成 · 信号支持搜索、筛选与表头排序 · <a href="api.json">JSON API</a></footer>
</div>
<script>
(function() {{
  // Warn if this report is not from today (Beijing) — the cron may have been skipped.
  const subEl = document.querySelector('.sub');
  const genDate = ((subEl && subEl.dataset.gen) || '').slice(0, 10);
  const refDate = ((subEl && subEl.dataset.ref) || '').slice(0, 10);
  const todayBJ = new Date(Date.now() + 8 * 3600 * 1000).toISOString().slice(0, 10);
  function warn(msg) {{
    const w = document.createElement('div');
    w.style.cssText = 'background:#7f1d1d;color:#fecaca;padding:10px 14px;border-radius:8px;margin:0 0 12px;font-size:13px';
    w.textContent = msg;
    subEl.after(w);
  }}
  if (genDate && genDate !== todayBJ) {{
    warn('⚠️ 本报告生成于 ' + genDate + '，非今日数据（定时任务可能未触发，信号已过期）。');
  }}
  // 数据日期落后生成日期几个工作日：整批数据源失效时，页面原先看起来完全正常。
  function bdays(a, b) {{
    const d1 = new Date(a + 'T00:00:00Z'), d2 = new Date(b + 'T00:00:00Z');
    if (isNaN(d1) || isNaN(d2) || d2 <= d1) return 0;
    let n = 0;
    for (let d = new Date(d1); d < d2; d.setUTCDate(d.getUTCDate() + 1)) {{
      const wd = d.getUTCDay();
      if (wd !== 0 && wd !== 6) n++;
    }}
    return n;
  }}
  const lag = (refDate && genDate) ? bdays(refDate, genDate) : 0;
  if (lag > 1) {{
    warn('⚠️ 数据日期 ' + refDate + ' 比生成日期落后 ' + lag + ' 个工作日（若非长假，请检查数据源是否失效）。');
  }}
  const pro = document.getElementById('pro-section');
  const panelLinks = Array.from(document.querySelectorAll('.section-nav a[data-panel]'));
  const panels = Array.from(document.querySelectorAll('.pro-panel'));
  function activatePanel(id, updateHash) {{
    if (!pro || !panels.some(panel => panel.id === id)) return;
    pro.open = true;
    panels.forEach(panel => panel.classList.toggle('active', panel.id === id));
    panelLinks.forEach(link => {{
      const active = link.dataset.panel === id;
      link.classList.toggle('active', active);
      if (active) link.setAttribute('aria-current', 'true');
      else link.removeAttribute('aria-current');
    }});
    if (updateHash) history.replaceState(null, '', '#' + id);
  }}
  panelLinks.forEach(link => link.addEventListener('click', event => {{
    event.preventDefault();
    activatePanel(link.dataset.panel, true);
  }}));
  document.querySelectorAll('[data-open-pro]').forEach(link => link.addEventListener('click', () => {{
    activatePanel(link.getAttribute('href').slice(1), false);
    pro.scrollIntoView({{block:'start'}});
  }}));
  window.addEventListener('hashchange', () => activatePanel(location.hash.slice(1), false));
  if (pro) {{
    const initialPanel = location.hash.slice(1);
    if (panels.some(panel => panel.id === initialPanel)) {{
      activatePanel(initialPanel, false);
      pro.scrollIntoView({{block:'start'}});
    }}
    pro.addEventListener('toggle', () => {{
      const label = document.getElementById('pro-summary-label');
      label.textContent = '专业研究区（市场 · 信号 · 风险事件 · AI · 复盘）· 点击'
        + (pro.open ? '收起' : '展开');
    }});
  }}

  const table = document.getElementById('signals');
  if (!table) return;
  const ths = table.querySelectorAll('th[data-i]');
  const tbody = table.tBodies[0];
  const rows = Array.from(tbody.rows);
  let sortI = 3, desc = true;
  function applySort() {{
    rows.sort((a, b) => {{
      const av = a.cells[sortI].dataset.v, bv = b.cells[sortI].dataset.v;
      const an = parseFloat(av), bn = parseFloat(bv);
      const cmp = (!isNaN(an) && !isNaN(bn)) ? an - bn
        : String(av).localeCompare(String(bv), 'zh');
      return desc ? -cmp : cmp;
    }});
    rows.forEach(row => tbody.appendChild(row));
    ths.forEach(th => {{
      const active = +th.dataset.i === sortI;
      th.setAttribute('aria-sort', active ? (desc ? 'descending' : 'ascending') : 'none');
      th.querySelector('.sort-icon').textContent = active ? (desc ? '↓' : '↑') : '⇅';
    }});
  }}
  ths.forEach(th => th.querySelector('button').addEventListener('click', () => {{
    const i = +th.dataset.i;
    if (i === sortI) desc = !desc;
    else {{ sortI = i; desc = ![0, 1].includes(i); }}
    applySort();
  }}));

  const search = document.getElementById('signal-search');
  const market = document.getElementById('signal-market');
  const view = document.getElementById('signal-view');
  const kind = document.getElementById('signal-kind');
  const count = document.getElementById('filter-count');
  const empty = document.getElementById('no-filter-results');
  function applyFilters() {{
    const query = search.value.trim().toLowerCase();
    let visible = 0;
    rows.forEach(row => {{
      const matchesQuery = !query || row.dataset.search.includes(query);
      const matchesMarket = market.value === 'all' || row.dataset.market === market.value;
      const matchesKind = kind.value === 'all' || row.dataset.kind === kind.value;
      const matchesView = view.value === 'all'
        || (view.value === 'risk' && row.dataset.risk === '1')
        || (view.value === 'top15' && row.dataset.top15 === '1')
        || (['up', 'down'].includes(view.value) && row.dataset.direction === view.value);
      const show = matchesQuery && matchesMarket && matchesKind && matchesView;
      row.hidden = !show;
      if (show) visible++;
    }});
    count.textContent = '显示 ' + visible + ' / ' + rows.length + ' 只';
    empty.hidden = visible !== 0;
    const url = new URL(window.location.href);
    [['q', query, ''], ['market', market.value, 'all'],
     ['view', view.value, 'all'], ['kind', kind.value, 'all']].forEach(([key, value, fallback]) => {{
      if (value && value !== fallback) url.searchParams.set(key, value);
      else url.searchParams.delete(key);
    }});
    history.replaceState(null, '', url.pathname + url.search + url.hash);
  }}
  const params = new URLSearchParams(location.search);
  search.value = params.get('q') || '';
  [[market, 'market'], [view, 'view'], [kind, 'kind']].forEach(([control, key]) => {{
    const value = params.get(key);
    if (value && Array.from(control.options).some(option => option.value === value)) control.value = value;
  }});
  [market, view, kind].forEach(control => control.addEventListener('change', applyFilters));
  search.addEventListener('input', applyFilters);
  document.getElementById('reset-filters').addEventListener('click', () => {{
    search.value = '';
    market.value = view.value = kind.value = 'all';
    applyFilters();
    search.focus();
  }});
  applySort();
  applyFilters();
}})();
</script>
</body>
</html>
"""


DIR_RANK = {"UP": 2, "NEUTRAL": 1, "DOWN": 0}  # sort order for the 方向 column

# A signals snapshot older than this is too stale to republish even with a
# banner; the page keeps the explicit scan-failure block instead.
SIGNALS_FALLBACK_MAX_DAYS = 7


def _fallback_snapshot(kind, today, max_age_days=None):
    """Last good snapshot of a kind, or None. Never raises: a store outage
    must degrade to 'no fallback', not crash the report."""
    if not (os.environ.get("SUPABASE_URL") and os.environ.get("SUPABASE_KEY")):
        return None
    try:
        from src.data_providers.supabase_store import load_snapshot
        snap = load_snapshot(kind)
    except Exception as e:
        print(f"warning: snapshot fallback {kind} failed: {e}", file=sys.stderr)
        return None
    if not snap or not snap.get("payload"):
        return None
    if max_age_days is not None:
        try:
            age = (datetime.strptime(today, "%Y-%m-%d")
                   - datetime.strptime(snap["date"], "%Y-%m-%d")).days
        except (ValueError, KeyError, TypeError):
            return None
        if age < 0 or age > max_age_days:
            return None
    return snap


def _stale_note(kind, fallbacks):
    date = (fallbacks or {}).get(kind)
    if not date:
        return ""
    return (f"<div class='legend' style='color:var(--warn)'>"
            f"今日更新失败，此为 {html.escape(str(date))} 快照</div>")


def _coverage(rows, regime, review):
    markets = (regime or {}).get("markets") or {}
    expected = sum(int(m.get("expected", m.get("n", 0)) or 0) for m in markets.values())
    r = (review or {}).get("review") or {}
    emitted = int(r.get("emitted", 0) or 0)
    scored = int(r.get("scored", r.get("n", 0)) or 0)
    # Dropped symbols stop receiving bars, so only their unscored calls are
    # excluded from coverage; existing bars remain scorable.
    unscorable = int(r.get("unscorable", 0) or 0)
    scorable = max(emitted - unscorable, 0)
    ratio = min(scored / scorable, 1.0) if scorable else None
    degraded = ((expected and len(rows) < expected)
                or (ratio is not None and ratio < 0.8))
    return {
        "expected": expected,
        "results": len(rows),
        "review_emitted": emitted,
        "review_scored": scored,
        "review_scorable": scorable,
        "review_unscorable": unscorable,
        "review_coverage": round(ratio, 4) if ratio is not None else None,
        "degraded": bool(degraded),
    }


def _exposure_values(regime):
    """Suggested exposures of main markets + research baskets, in display order."""
    markets = (regime or {}).get("markets") or {}
    research = (regime or {}).get("research_baskets") or {}
    return [float(m.get("suggested_exposure") or 0)
            for m in list(markets.values()) + list(research.values())]


def regime_card(payload):
    """Market regime + suggested exposure — the project's most robust edge."""
    markets = (payload or {}).get("markets") or {}
    research_baskets = (payload or {}).get("research_baskets") or {}
    if not markets and not research_baskets:
        return ""
    cards = []
    entries = [(g, m, False) for g, m in markets.items()]
    entries += [(f"{name}（研究）", m, True) for name, m in research_baskets.items()]
    for g, m, is_research in entries:
        bull = m.get("regime") == "bull"
        exp = m.get("suggested_exposure") or 0
        trend_exp = m.get("trend_exposure", exp)
        scaled = f"（趋势 {trend_exp:.0%} × 波动率下调）" if trend_exp > exp else ""
        position_label = "研究仓位" if is_research else "建议仓位"
        spike = " · ETF 放量（仅提示，不改仓位）" if m.get("spike_today") else ""
        gap = m.get("gap50")
        gap_str = f"MA50 {gap:+.1%}" if isinstance(gap, (int, float)) else "MA50 n/a"
        vol = m.get("vol20")
        vol_str = f" · 波动率 {vol:.0%}" if isinstance(vol, (int, float)) else ""
        n = m.get("contributing", m.get("n", 0))
        expected = m.get("expected", m.get("n", n))
        data_date = m.get("data_date", "-")
        research = m.get("execution_research")
        research_str = ""
        if research:
            s, b = research["strategy"], research["buy_hold"]
            research_str = (
                f"<div style='font-size:11px;color:var(--muted);margin-top:6px'>"
                f"开盘执行回溯（非承诺）：策略 {s['total_return']:+.1%} / "
                f"Sharpe {s['sharpe']:.2f} / 回撤 {s['max_drawdown']:.1%}；"
                f"持有 {b['total_return']:+.1%}；换仓 {s['rebalances']} 次。"
                "分数仓位、当前成分，未含整手/容量。</div>"
            )
            overlay = m.get("spike_overlay_research")
            if overlay:
                o = overlay["strategy"]
                research_str += (
                    f"<div style='font-size:11px;color:var(--muted);margin-top:2px'>"
                    f"放量满仓覆盖对照（未采用）：收益 {o['total_return']:+.1%} / "
                    f"Sharpe {o['sharpe']:.2f} / 回撤 {o['max_drawdown']:.1%}，"
                    f"换仓 {o['rebalances']} 次</div>"
                )
        liquidity = m.get("liquidity") or {}
        liquidity_parts = []
        if liquidity.get("hibor_1m") is not None:
            hibor = f"1个月HIBOR {liquidity['hibor_1m']:.2f}%"
            if liquidity.get("hibor_1m_change") is not None:
                hibor += f"（日{liquidity['hibor_1m_change'] * 100:+.1f}bp）"
            liquidity_parts.append(hibor)
        if liquidity.get("aggregate_balance_hkd_mn") is not None:
            liquidity_parts.append(f"总结余 {liquidity['aggregate_balance_hkd_mn'] / 100:.1f}亿港元")
        liquidity_str = ""
        if liquidity_parts:
            liquidity_str = (
                f"<div style='font-size:11px;color:var(--muted);margin-top:6px'>"
                f"流动性（不参与仓位）：{' · '.join(liquidity_parts)}"
                f"（{html.escape(str(liquidity.get('data_date', '-')))}）</div>"
            )
        cards.append(
            f"<div class='kv'><div class='k'>{html.escape(str(g))}（{n}/{expected} 只 · {data_date}）</div>"
            f"<div class='v' style='color:{'var(--up)' if bull else 'var(--down)'}'>"
            f"{'多头' if bull else '空头'} · {position_label} {exp:.0%}{scaled}{spike}</div>"
            f"<div style='font-size:12px;color:var(--muted)'>{gap_str} · "
            f"{m.get('trend_strength', 0)}/3 均线上方{vol_str}</div>"
            f"{liquidity_str}{research_str}</div>"
        )
    return (
        "<div class='card' style='margin-bottom:16px'>"
        "<div style='font-size:13px;color:var(--muted);margin-bottom:10px'>"
        "Watchlist 篮子状态 · 建议仓位（趋势风控 + 波动率目标；宽基 ETF 为独立研究仓位。"
        "各卡含次日开盘调仓与换仓成本回溯，非收益承诺）</div>"
        "<div class='legend'>篮子 = 各成分按自身首个有效收盘归一化后取均值（初始等股数、权重随涨幅漂移，"
        "并非每日再平衡等权）：超额对构造敏感，回撤改善在多种构造下都成立，宽基 ETF 口径下超额较稳定"
        "（口径对比见 docs/TRADING_LOGIC.md §8）。</div>"
        f"<div class='grid'>{''.join(cards)}</div></div>"
    )


def ledger_note(signal_stats):
    """Where the measured hit rates come from: live opinions vs replayed history."""
    if (signal_stats or {}).get("scope") == "live":
        live = (signal_stats.get("sources") or {}).get("live", 0)
        return ("<div class='legend'>本次只统计实时发出的观点 "
                f"{live} 条；历史回放不参与每日更新，可用手动完整统计重新计算。</div>")
    src = (signal_stats or {}).get("sources") or {}
    live, replay = src.get("live", 0), src.get("replay", 0)
    if not (live or replay):
        return ""
    return ("<div class='legend'>命中率样本构成：当日实发观点 "
            f"{live} 条、历史回放重算 {replay} 条"
            "（回放是用当前数据重算当时的规则输出，不等于当日真实发出的观点）。"
            "页面的命中率与重要程度只采用实时记录；旧格式文件没有分列统计时不展示混合命中率。</div>")


def trend_baseline_warning(signal_stats):
    h1 = ((_measured_indicators(signal_stats).get("_trend") or {}).get("h1") or {})
    edge = h1.get("edge_vs_best_baseline")
    if edge is None or edge >= 0:
        return ""
    return ("<div class='legend' style='color:var(--up)'>当前单股主信号跑输同期最好恒定方向基线 "
            f"{abs(edge):.1%}，仅作研究，不可作为买卖依据。</div>")


def read_signals(src):
    """Parse scan output; returns (rows, ok).

    ok=False means the scan step itself failed (missing/unparseable file) —
    that must not be published as "no signals today".
    """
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
        return [], False
    return [r for r in rows if isinstance(r, dict) and "error" not in r], True


def load_rows(src):
    """Rows only (kept for callers that do not care whether the scan failed)."""
    return read_signals(src)[0]


def _measured_indicators(signal_stats):
    """Only explicit live calls drive displayed measurements, never replay pools."""
    return (signal_stats or {}).get("live_indicators") or {}


def importance_tier(signal_stats, key, fallback):
    """Measured 1-day hit rate decides the tier once published by the ledger.

    >=55% high, 50-55% mid, <50% low; a negative edge vs the best constant
    baseline always forces low. Unpublished rates fall back to the heuristic
    in indicator_guide (and the caller marks it as heuristic).
    """
    h1 = (_measured_indicators(signal_stats).get(key or "") or {}).get("h1") or {}
    rate = h1.get("hit_rate")
    if rate is None:
        return fallback, False
    edge = h1.get("edge_vs_best_baseline")
    if edge is not None and edge < 0:
        return 1, True
    return (3 if rate >= 0.55 else 2 if rate >= 0.50 else 1), True


def hit_rate_str(signal_stats, key):
    """Measured 1-day hit rate for an indicator; counts only below the sample gate."""
    entry = _measured_indicators(signal_stats).get(key or "")
    h1 = (entry or {}).get("h1") or {}
    n = h1.get("n", 0)
    if not n:
        return ""
    rate = h1.get("hit_rate")
    sessions = h1.get("sessions")
    if rate is None:
        min_samples = (signal_stats or {}).get("min_samples", 30)
        min_sessions = (signal_stats or {}).get("min_sessions", 10)
        lacks = []
        if n < min_samples:
            lacks.append(f"不足 {min_samples} 条")
        if sessions is not None and min_sessions is not None and sessions < min_sessions:
            lacks.append(f"仅 {sessions} 个信号日，不足 {min_sessions} 个")
        detail = "，".join(lacks) or "样本尚未到期"
        return f"<div class='why'>实测样本 {n} 条（{html.escape(detail)}，暂不给命中率）</div>"
    baseline = h1.get("best_baseline")
    edge = h1.get("edge_vs_best_baseline")
    suffix = (f"，最好恒定向基准 {baseline:.0%}，差 {edge:+.1%}"
              if baseline is not None and edge is not None else "")
    # Cluster-robust interval groups same-day opinions by signal date.
    ci = h1.get("hit_rate_ci95")
    scope = f"按 {sessions} 个信号日聚类 " if sessions else ""
    ci_text = f"，{scope}95%CI {ci[0]:.0%}–{ci[1]:.0%}" if ci else ""
    return f"<div class='why'>实时记录 1 日命中率 {rate:.0%}（n={n}{ci_text}）{suffix}</div>"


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
        f"日历 / 关键日期研究 · 信号生成日：{t.get('date', '-')}（不是预测日）· 窗口：{today_str}</div>"
        f"<div style='font-size:12px;color:var(--muted);margin-bottom:8px'>{html.escape(payload.get('caveat', ''))}</div>"
        "<table><thead><tr><th>窗口</th><th>次日上涨概率</th><th>次日均值</th><th>样本</th></tr></thead>"
        f"<tbody>{rows}</tbody></table></div>"
    )


def etf_volume_card(payload):
    if not payload or not payload.get("rows"):
        return ""
    rows = "".join(
        f"<tr><td>{r['code']}</td><td>{html.escape(r['name'])}</td>"
        f"<td>{r.get('data_date', '-')}</td>"
        f"<td>{r['vol_ratio_today']:.2f}</td>"
        f"<td class='{'UP' if r['triggered_today'] else 'NEUTRAL'}'>"
        f"{'放量触发' if r['triggered_today'] else '未触发'}</td>"
        f"<td>{r['p_up']:.0%}</td><td>{r['mean_bp']:+.0f}bp</td>"
        f"<td>{r['strategy_cagr']:+.1%} / {r['strategy_sharpe']:.2f}</td></tr>"
        for r in payload["rows"]
    )
    skipped = payload.get("skipped") or []
    skip_note = ""
    if skipped:
        items = "；".join(
            f"{html.escape(str(s.get('name') or ''))}（{html.escape(str(s.get('code') or ''))}）："
            f"{html.escape(str(s.get('reason') or '未满足样本条件'))}"
            for s in skipped
        )
        skip_note = (f"<div class='legend' style='margin-top:6px'>未列出的 "
                     f"{len(skipped)} 只：{items}</div>")
    return (
        "<div class='card' style='margin-bottom:16px'>"
        f"<div style='font-size:13px;color:var(--muted);margin-bottom:6px'>"
        f"权益 ETF 放量信号（量比 &gt;{payload['threshold']:.0f}）· 放量日次日上涨概率与均值 · "
        f"历史收盘到收盘研究，非次日开盘可成交业绩；原策略为「放量日持仓/平日空仓」，仅扣 {payload['cost']:.1%}/次 假设成本</div>"
        f"<div style='font-size:12px;color:var(--muted);margin-bottom:8px'>{html.escape(payload['caveat'])}</div>"
        "<table><thead><tr><th>代码</th><th>名称</th><th>数据日</th><th>今日量比</th><th>今日信号</th>"
        "<th>放量日次日P(涨)</th><th>次日均值</th><th>策略年化/Sharpe</th></tr></thead>"
        f"<tbody>{rows}</tbody></table>{skip_note}</div>"
    )


def hk_gap_card(payload):
    if not payload or not payload.get("rows"):
        return ""
    rows = "".join(
        f"<tr><td>{r['code']}</td><td>{html.escape(r['name'])}</td>"
        f"<td class='{'UP' if r['adr_ret'] > 0 else 'DOWN'}'>{r['adr_ret']:+.2%}</td>"
        f"<td class='{'UP' if r['direction'] > 0 else 'DOWN'}'>"
        f"{'高开' if r['direction'] > 0 else '低开'}</td>"
        f"<td>{r['hit_rate']:.0%}（n={r.get('n', 0)}）</td></tr>"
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
        f"<tbody>{rows}</tbody></table>"
        "<div style='font-size:12px;color:var(--muted);margin-top:6px'>按历史命中率降序展示前 8 只："
        "这是历史表现最好的几只，未来会向均值回归，请勿当作预期胜率。</div></div>"
    )


def review_card(payload):
    r = (payload or {}).get("review")
    if not r:
        return ""
    all_rows = r.get("rows") or []
    n = r.get("n", len(all_rows))
    if len(all_rows) > 8:
        shown = all_rows[:4] + list(reversed(all_rows[-4:]))
        note = "展示实际涨跌最差 4 只与最好 4 只"
    else:
        shown = all_rows
        note = f"展示全部 {len(all_rows)} 只"
    rows = "".join(
        f"<tr><td>{x['code']}</td><td class='name'>{html.escape(STOCK_NAMES.get(x['code'], ''))}</td>"
        f"<td class='{'UP' if x['predicted'] > 0 else 'DOWN'}'>"
        f"{'看涨' if x['predicted'] > 0 else '看跌'}</td>"
        f"<td class='{'UP' if x['actual'] > 0 else 'DOWN'}'>{x['actual']:+.2%}</td>"
        f"<td>{'✓' if x['hit'] else '✗'}</td></tr>"
        for x in shown
    )
    rate = r.get("hit_rate")
    rate_str = f"（{rate:.0%}）" if (rate is not None and n >= 10) else "（样本不足 10，不给命中率）"
    coverage = f"评分覆盖 {r.get('scored', n)}/{r.get('emitted', n)}"
    if r.get("missing"):
        coverage += f"，{r['missing']} 条因缺数据未评分"
    if r.get("unscorable"):
        coverage += (f"（其中 {r['unscorable']} 条的标的已退出 watchlist，"
                     "行情不再更新，无法再评分）")
    rs = r.get("rolling_summary") or {}
    rolling = ""
    if rs.get("days", 0) > 1 and rs.get("hit_rate") is not None:
        rolling = (
            f"近 {rs['days']} 个可评分信号日合计 {rs['hits']}/{rs['n']} = "
            f"{rs['hit_rate']:.0%}（覆盖 {rs.get('scored', rs['n'])}/"
            f"{rs.get('emitted', rs['n'])}）。单日命中率波动很大，"
            "多日合计仍只是研究口径。"
        )
    groups = " · ".join(
        f"{side} {g['hits']}/{g['n']}，次日均值 {g['mean_actual']:+.2%}"
        for side in ("UP", "DOWN")
        for g in [(r.get("by_direction") or {}).get(side)] if g and g.get("n")
    )
    e = r.get("execution") or {}
    if e.get("n") and e.get("median_net_return") is not None:
        execution = (
            f"累计实时 UP 的可执行模拟 {e['n']} 笔：平均毛收益 {e['mean_gross_return']:+.2%}，"
            f"扣 {e.get('cost_bps', 20)}bp 后平均净收益 {e['mean_net_return']:+.2%}，"
            f"每笔中位数 {e['median_net_return']:+.2%}；{e['sessions']} 个信号日按日等权平均 "
            f"{e['mean_session_net_return']:+.2%}，正收益日 {e['positive_sessions']}/{e['sessions']}。"
        )
    elif e.get("n"):
        execution = (
            f"累计实时 UP 的可执行模拟 {e['n']} 笔：平均毛收益 {e['mean_gross_return']:+.2%}，"
            f"扣 {e.get('cost_bps', 20)}bp 后平均净收益 {e['mean_net_return']:+.2%}。"
        )
    else:
        execution = "累计实时 UP 暂无可执行模拟结果。"
    if "research_gate_pass" in e:
        if e["research_gate_pass"]:
            execution += "已达到前向研究门槛（仍非盈利保证）。"
        elif e.get("sample_ready"):
            execution += "样本量已足，但按日平均与中位净收益未同时为正，研究门槛未通过。"
        else:
            execution += (f"前向研究门槛未通过：至少 30 笔/10 个信号日，"
                          f"当前 {e.get('n', 0)} 笔/{e.get('sessions', 0)} 日。")

    def market_return(market, g):
        text = f"{market} {g['n']} 笔"
        if g.get("sessions") is not None:
            text += f"/{g['sessions']} 日"
        text += f"，净 {g['mean_net_return']:+.2%}"
        if g.get("median_net_return") is not None:
            text += f"，中位 {g['median_net_return']:+.2%}"
        return text

    market_returns = " · ".join(
        market_return(market, g)
        for market, g in (e.get("by_market") or {}).items() if g.get("n")
    )
    if market_returns:
        execution += f"分市场：{market_returns}。"
    execution += (
        "口径：A股次日开盘买入、再下一交易日开盘卖出；港/美次日开盘买入、当日收盘卖出。"
        "DOWN 仅表示回避/减仓，不按做空获利计算。历史均值不代表未来；总体或任一分市场少于 30 笔、"
        "或少于 10 个信号日，均不构成交易依据。"
    )
    return (
        "<div class='card' style='margin-bottom:16px'>"
        f"<div style='font-size:13px;color:var(--muted);margin-bottom:8px'>"
        f"最近一次方向研究复盘 · 信号收盘日 {r['date']}（次日收盘结算）· 收盘到收盘、未扣成本："
        f"{r['hits']}/{n} 命中{rate_str} · {coverage}</div>"
        f"<div style='font-size:12px;color:var(--muted);margin-bottom:6px'>{groups}</div>"
        + (f"<div style='font-size:12px;color:var(--muted);margin-bottom:6px'>{rolling}</div>"
           if rolling else "")
        + f"<div style='font-size:12px;color:var(--muted);margin-bottom:8px'>{execution}</div>"
        "<table><thead><tr><th>代码</th><th>名称</th><th>预测</th><th>次日实际</th><th>方向命中</th></tr></thead>"
        f"<tbody>{rows}</tbody></table>"
        f"<div style='font-size:12px;color:var(--muted);margin-top:6px'>{note}</div></div>"
    )


def market_context_card(context):
    if not context:
        return ""
    sections = [f"<div class='legend'>数据截止 {html.escape(str(context.get('as_of') or '-'))}；"
                "事件只代表已抓取材料，情绪为价格/风险代理，宏观附数据日期与覆盖范围。</div>"]
    coverage = context.get("data_coverage") or {}
    if coverage:
        external_coverage = coverage.get("external_markets") or {}
        fred_coverage = coverage.get("fred_macro") or {}
        sections.append(
            f"<div class='legend'>数据完整性：外部行情 {external_coverage.get('returned', 0)}/"
            f"{external_coverage.get('expected', 0)} · FRED {fred_coverage.get('returned', 0)}/"
            f"{fred_coverage.get('expected', 0)} · 当日事件 {coverage.get('same_day_events', 0)} 条。</div>"
        )
    events = context.get("same_day_events") or []
    if events:
        body = []
        for event in events[:10]:
            title = html.escape(str(event.get("title") or ""))
            url = str(event.get("url") or "")
            if url.startswith(("https://", "http://")):
                title = f"<a href='{html.escape(url)}' target='_blank' rel='noopener noreferrer'>{title}</a>"
            body.append(
                f"<tr><td>{html.escape(str(event.get('date') or '-'))}</td>"
                f"<td>{html.escape(str(event.get('code') or '-'))}</td>"
                f"<td>{html.escape(str(event.get('source') or '-'))}</td><td>{title}</td></tr>"
            )
        sections.append(
            "<div class='section-title'>当日事件</div><table><thead><tr><th>日期</th><th>代码</th>"
            f"<th>来源</th><th>标题</th></tr></thead><tbody>{''.join(body)}</tbody></table>"
        )
    else:
        recent = context.get("recent_events") or []
        latest = max((str(event.get("date") or "") for event in recent), default="")
        sections.append("<div class='legend'>本次抓取没有当日事件"
                        + (f"；最近已抓取材料日期为 {html.escape(latest)}。" if latest else "。") + "</div>")
    sentiment = context.get("sentiment_proxies") or {}
    if sentiment:
        body = []
        for market, values in sentiment.items():
            def pct(key):
                value = values.get(key)
                return f"{value:.1%}" if value is not None else "-"
            body.append(
                f"<tr><td>{html.escape(market)}</td><td>{html.escape(str(values.get('proxy_label') or '-'))}</td>"
                f"<td>{pct('trend_breadth_up')}</td><td>{pct('median_ma50_gap')}</td>"
                f"<td>{pct('median_momentum_20d')}</td><td>{pct('risk_event_share')}</td>"
                f"<td>{pct('high_volatility_share')}</td></tr>"
            )
        sections.append(
            "<div class='section-title'>市场情绪代理</div><table><thead><tr><th>市场</th><th>状态</th>"
            "<th>趋势宽度</th><th>MA50中位偏离</th><th>20日中位动量</th><th>风险事件占比</th><th>高波动占比</th>"
            f"</tr></thead><tbody>{''.join(body)}</tbody></table>"
            f"<div class='legend'>{html.escape(str(context.get('sentiment_method') or ''))}</div>"
        )
    macro = context.get("macro") or {}
    external = context.get("external_markets") or []
    if external:
        body = []
        for values in external:
            def ret(key):
                value = values.get(key)
                return f"{value:+.1%}" if value is not None else "-"
            stale = "（过期）" if values.get("stale") else ""
            if values.get("freshness_checked") is False:
                stale = "（新鲜度未核验）"
            body.append(
                f"<tr><td>{html.escape(str(values.get('name') or values.get('symbol') or '-'))}</td>"
                f"<td>{html.escape(str(values.get('market') or '-'))}</td>"
                f"<td>{html.escape(str(values.get('data_date') or '-'))}{stale}</td>"
                f"<td>{values.get('close') if values.get('close') is not None else '-'}</td>"
                f"<td>{ret('return_1d')}</td><td>{ret('return_5d')}</td><td>{ret('return_20d')}</td></tr>"
            )
        sections.append(
            "<div class='section-title'>外部市场与宏观资产（最近完成交易日）</div>"
            "<table><thead><tr><th>市场/资产</th><th>地区</th><th>数据日</th><th>收盘</th>"
            f"<th>1日</th><th>5日</th><th>20日</th></tr></thead><tbody>{''.join(body)}</tbody></table>"
        )
    markets = macro.get("markets") or {}
    if markets:
        parts = []
        for market, values in markets.items():
            text = f"<b>{html.escape(market)}</b> {html.escape(str(values.get('regime') or '-'))}"
            if values.get("vol20") is not None:
                text += f" · 波动 {values['vol20']:.1%}"
            if values.get("data_date"):
                text += f" · {html.escape(str(values['data_date']))}"
            liquidity = values.get("liquidity") or {}
            if liquidity.get("hibor_1m") is not None:
                text += (f" · 1月HIBOR {liquidity['hibor_1m']:.2f}%"
                         f"（{html.escape(str(liquidity.get('data_date') or '-'))}）")
            parts.append(f"<li>{text}</li>")
        sections.append("<div class='section-title'>宏观与流动性</div><ul>"
                        + "".join(parts) + "</ul>")
    coverage = (macro.get("coverage") or {}).get("note")
    official = macro.get("official_indicators") or []
    if official:
        body = []
        for values in official:
            change = values.get("yoy_pct") if values.get("yoy_pct") is not None else values.get("change")
            change_text = ""
            if change is not None:
                change_text = (f"同比 {change:.2f}%" if values.get("yoy_pct") is not None
                               else f"较上期 {change:+.3f}")
            name = html.escape(str(values.get("name") or values.get("series_id") or "-"))
            url = str(values.get("source_url") or "")
            if url.startswith("https://"):
                name = f"<a href='{html.escape(url)}' target='_blank' rel='noopener noreferrer'>{name}</a>"
            body.append(
                f"<tr><td>{name}</td><td>{html.escape(str(values.get('observation_date') or '-'))}</td>"
                f"<td>{values.get('value')} {html.escape(str(values.get('unit') or ''))}</td>"
                f"<td>{html.escape(change_text)}</td><td>{html.escape(str(values.get('fetched_at') or '-'))}</td></tr>"
            )
        sections.append(
            "<div class='section-title'>官方宏观指标（FRED现值）</div><table><thead><tr>"
            "<th>指标</th><th>观察期</th><th>数值</th><th>变化</th><th>抓取时间</th>"
            f"</tr></thead><tbody>{''.join(body)}</tbody></table>"
        )
    if coverage:
        sections.append(f"<div class='legend'>{html.escape(str(coverage))}</div>")
    return ("<details class='card' style='margin-bottom:16px'><summary style='font-size:13px;"
            "color:var(--muted)'>当日事件 · 情绪代理 · 宏观环境</summary>"
            f"<div style='margin-top:10px'>{''.join(sections)}</div></details>")


def commentary_card(c):
    if not c or not c.get("text"):
        return ""
    model = html.escape(str(c.get("model", "")))
    text = html.escape(str(c["text"])).replace("\n", "<br>")
    return (
        "<details class='card' style='margin-bottom:16px'>"
        f"<summary style='font-size:13px;color:var(--muted)'>AI 市场点评（可选） · 模型 {model} · AI 生成，仅供阅读</summary>"
        f"<div style='font-size:14px;line-height:1.7;margin-top:10px'>{text}</div></details>"
    )


def _item_horizon(item, horizon):
    values = (item.get("horizons") or {}).get(f"h{horizon}") or {}
    if horizon == 1 and not values:
        values = {"probability_up": item.get("probability_up"),
                  "direction": item.get("direction"),
                  "target_date": item.get("target_date")}
    return values


def _decision_progress(label, stats, min_samples, min_sessions):
    scored, sessions = stats.get("n") or 0, stats.get("sessions") or 0
    text = (f"{label}累计已评分 {scored} 条 / {sessions} 个信号日"
            f"（公布门槛 {min_samples} 条且 {min_sessions} 个信号日）")
    if stats.get("hit_rate") is not None:
        text += f"；命中率 {stats['hit_rate']:.1%}"
        ci = stats.get("hit_rate_ci95")
        if ci:
            text += f"（95%CI {ci[0]:.0%}–{ci[1]:.0%}，按信号日聚类）"
        if stats.get("edge_vs_best_baseline") is not None:
            text += f"，相对最好恒定基线 {stats['edge_vs_best_baseline']:+.1%}"
    else:
        text += "；样本不足或尚未到期，暂不公布命中率"
    return text


def decision_research_card(decisions, decision_stats, news_decisions, rows,
                           decision_quality=None, risk_brief=None):
    items = (decisions or {}).get("items") or []
    news_items = (news_decisions or {}).get("items") or []
    brief_items = (risk_brief or {}).get("items") or []
    indicators = (decision_stats or {}).get("indicators") or {}
    stats = (indicators.get("_decider") or {}).get("h1") or {}
    stats5 = (indicators.get("_decider_5d") or {}).get("h5") or {}
    quality = (decision_quality or {}).get("quality") or {}
    if (not items and not news_items and not brief_items and not stats and not stats5
            and not decision_stats and not quality):
        return ""

    names = {row.get("stock_code"): row.get("stock_name") for row in rows}
    sections, summary = [], []
    scored = stats.get("n") or 0
    min_samples = (decision_stats or {}).get("min_samples", 30)
    min_sessions = (decision_stats or {}).get("min_sessions", 10)
    if decision_stats is not None:
        summary.append(f"1日 {scored} 条 · 5日 {stats5.get('n') or 0} 条")
    if items or decision_stats:
        content = [
            f"<div class='legend'>{html.escape(_decision_progress('1 日', stats, min_samples, min_sessions))}</div>",
            f"<div class='legend'>{html.escape(_decision_progress('5 日', stats5, min_samples, min_sessions))}</div>",
        ]
        if items:
            up = sum(item.get("direction") == "UP" for item in items)
            down = sum(item.get("direction") == "DOWN" for item in items)
            sampled = (decisions or {}).get("sampled") or len(items)
            partial = (f" · 抽样 {sampled} 条中作答 {len(items)} 条"
                       if sampled > len(items) else "")
            summary.insert(0, f"影子 {len(items)}/{sampled} 条" if partial else f"影子 {len(items)} 条")
            model_counts = {}
            for item in items:
                m = item.get("model")
                if m:
                    model_counts[str(m)] = model_counts.get(str(m), 0) + 1
            if model_counts:
                model_label = "、".join(f"{m}（{n} 条）" for m, n in model_counts.items())
            else:
                model_label = str((decisions or {}).get("model") or "-")
            model = html.escape(model_label)
            content.append(
                f"<div class='legend'>模型 {model} · 信号日 {html.escape(str((decisions or {}).get('session') or '-'))}"
                f"{partial} · 1日 UP {up} / DOWN {down}。P(涨) 是模型输出，不是已验证胜率；"
                "control 不接收风险详情，risk 接收完整风险上下文；同一股票固定分组，影子观点不参与主信号。</div>"
            )
            body = []
            for item in sorted(items, key=lambda x: x.get("probability_up") or 0, reverse=True):
                code = str(item.get("code") or "")
                name = names.get(code) or STOCK_NAMES.get(code) or code
                h1, h5 = _item_horizon(item, 1), _item_horizon(item, 5)
                d1, d5 = h1.get("direction") or "NEUTRAL", h5.get("direction") or "NEUTRAL"
                p1, p5 = h1.get("probability_up"), h5.get("probability_up")
                arm = item.get("experiment_arm") or "legacy"
                bucket = item.get("risk_bucket") or "legacy"
                arm_label = f"{arm} / {bucket}"
                p1_text = f"{p1:.1%}" if p1 is not None else "-"
                p5_text = f"{p5:.1%}" if p5 is not None else "-"
                body.append(
                    f"<tr><td>{html.escape(code)}</td><td class='name'>{html.escape(str(name))}</td>"
                    f"<td>{html.escape(arm_label)}</td>"
                    f"<td class='{html.escape(d1)}'>{html.escape(d1)} {p1_text}</td>"
                    f"<td>{html.escape(str(h1.get('target_date') or '-'))}</td>"
                    f"<td class='{html.escape(d5)}'>{html.escape(d5)} {p5_text}</td>"
                    f"<td>{html.escape(str(h5.get('target_date') or '-'))}</td></tr>"
                )
            content.append(
                "<table><thead><tr><th>代码</th><th>名称</th><th>实验组</th>"
                "<th>1日方向 / P(涨)</th><th>1日目标</th><th>5日方向 / P(涨)</th><th>5日目标</th>"
                f"</tr></thead><tbody>{''.join(body)}</tbody></table>"
            )
        arm_rows = []
        for arm, label in (("control", "对照组"), ("risk", "风险增强组")):
            for horizon in (1, 5):
                suffix = "" if horizon == 1 else "_5d"
                values = ((indicators.get(f"_decider_{arm}{suffix}") or {})
                          .get(f"h{horizon}") or {})
                if not values:
                    continue
                hit = (f"{values['hit_rate']:.1%}" if values.get("hit_rate") is not None
                       else "样本不足")
                edge = (f"{values['edge_vs_best_baseline']:+.1%}"
                        if values.get("edge_vs_best_baseline") is not None else "-")
                arm_rows.append(
                    f"<tr><td>{label}</td><td>{horizon}日</td><td>{values.get('n') or 0}</td>"
                    f"<td>{values.get('sessions') or 0}</td><td>{hit}</td><td>{edge}</td></tr>"
                )
        if arm_rows:
            content.append(
                "<div class='legend' style='margin-top:12px'>固定分组消融实验：两组仅风险上下文不同；"
                "按各组实际发向样本评分，不与总体样本混算。</div>"
                "<table><thead><tr><th>组别</th><th>期限</th><th>已评分</th><th>信号日</th>"
                f"<th>命中率</th><th>相对基线</th></tr></thead><tbody>{''.join(arm_rows)}</tbody></table>"
            )
        sections.append("".join(content))
    if quality:
        quality_rows = []
        quality_details = []
        for group, label in (("overall", "总体"), ("control", "对照组"), ("risk", "风险增强组"),
                             ("normal", "普通状态"), ("reversal", "反转事件"),
                             ("high_volatility", "高波动"), ("reversal_high_vol", "反转+高波动")):
            for horizon in (1, 5):
                values = (quality.get(group) or {}).get(f"h{horizon}") or {}
                if not values.get("n"):
                    continue
                if values.get("brier") is None:
                    metric = "样本不足或尚未到期"
                else:
                    metric = f"Brier {values['brier']:.3f} / 基准 {values['baseline_brier']:.3f}"
                    if values.get("brier_skill") is not None:
                        metric += f" · 技巧 {values['brier_skill']:+.1%}"
                quality_rows.append(
                    f"<tr><td>{label}</td><td>{horizon}日</td><td>{values['n']}</td>"
                    f"<td>{values.get('sessions') or 0}</td><td>{html.escape(metric)}</td></tr>"
                )
                if group == "overall" and values.get("calibration"):
                    bins = []
                    for item in values["calibration"]:
                        actual = (f"{item['actual_up_rate']:.1%}"
                                  if item.get("actual_up_rate") is not None else "n<10")
                        bins.append(f"<tr><td>{item['bin']}</td><td>{item['n']}</td>"
                                    f"<td>{item['mean_probability_up']:.1%}</td><td>{actual}</td></tr>")
                    abstention = []
                    for item in values.get("abstention") or []:
                        hit = (f"{item['direction_hit_rate']:.1%}"
                               if item.get("direction_hit_rate") is not None else "样本不足")
                        abstention.append(
                            f"<tr><td>|P−0.5| ≥ {item['threshold']:.1f}</td><td>{item['n']}</td>"
                            f"<td>{item['coverage']:.1%}</td><td>{hit}</td></tr>"
                        )
                    quality_details.append(
                        f"<div class='legend' style='margin-top:10px'>{horizon}日概率校准与弃权研究"
                        "（仅评估，不改变发向规则）</div><table><thead><tr><th>概率区间</th><th>样本</th>"
                        f"<th>平均P</th><th>实际上涨</th></tr></thead><tbody>{''.join(bins)}</tbody></table>"
                        "<table><thead><tr><th>弃权阈值</th><th>剩余样本</th><th>覆盖率</th><th>命中率</th>"
                        f"</tr></thead><tbody>{''.join(abstention)}</tbody></table>"
                    )
        if quality_rows:
            summary.append("概率质量")
            sections.append(
                "<div class='legend' style='margin-top:14px'>概率质量：Brier 越低越好；"
                "基准为同批已评分样本的实际上涨率常数预测，技巧为正才优于该基准。"
                f"门槛同为 {min_samples} 条且 {min_sessions} 个信号日。</div>"
                "<table><thead><tr><th>组别</th><th>期限</th><th>已评分</th><th>信号日</th>"
                f"<th>Brier / 基准 / 技巧</th></tr></thead><tbody>{''.join(quality_rows)}</tbody></table>"
            )
            sections.extend(quality_details)
    if news_items:
        material = sum(bool(item.get("material")) for item in news_items)
        summary.append(f"公告 {len(news_items)} 条")
        body = []
        impact_labels = {"positive": "偏正面", "negative": "偏负面", "neutral": "中性"}
        impact_classes = {"positive": "UP", "negative": "DOWN", "neutral": "NEUTRAL"}
        for item in news_items:
            impact = item.get("impact") or "neutral"
            probability = item.get("material_probability") or 0
            material_text = "重要" if item.get("material") else "常规"
            body.append(
                f"<tr><td>{html.escape(str(item.get('date') or '-'))}</td>"
                f"<td>{html.escape(str(item.get('code') or '-'))}</td>"
                f"<td>{html.escape(str(item.get('source') or '-'))}</td>"
                f"<td>{html.escape(str(item.get('title') or '-'))}</td>"
                f"<td>{material_text}（{probability:.1%}）</td>"
                f"<td class='{impact_classes.get(impact, 'NEUTRAL')}'>"
                f"{impact_labels.get(impact, '中性')}</td></tr>"
            )
        sections.append(
            f"<div class='legend' style='margin-top:14px'>公告重要性：重要 {material} / {len(news_items)} 条；"
            "括号内为模型判断的重要概率，只作事件审计，不进入交易信号。</div>"
            "<table><thead><tr><th>日期</th><th>代码</th><th>来源</th><th>公告</th><th>重要性</th><th>影响</th>"
            f"</tr></thead><tbody>{''.join(body)}</tbody></table>"
        )
    if brief_items:
        summary.append(f"风险简报 {len(brief_items)} 只")
        cards = []
        for item in brief_items:
            code = str(item.get("code") or "")
            name = names.get(code) or STOCK_NAMES.get(code) or code
            citations = "".join(
                f"<li>{html.escape(str(citation))}</li>"
                for citation in (item.get("citations") or [])
            )
            citation_html = (f"<div class='why'><b>材料引用</b><ul>{citations}</ul></div>"
                             if citations else "<div class='why'>本次没有匹配的重要公告或当日事件引用。</div>")
            cards.append(
                f"<div style='margin-top:12px;padding:10px;border:1px solid var(--border);border-radius:8px'>"
                f"<b>{html.escape(str(name))} <span class='why'>{html.escape(code)}</span></b>"
                f"<div style='margin-top:6px;line-height:1.7'>{html.escape(str(item.get('analysis') or ''))}</div>"
                f"<div class='why' style='margin-top:6px'>后续观察：{html.escape(str(item.get('watch') or ''))}</div>"
                f"{citation_html}</div>"
            )
        sections.append(
            "<div class='legend' style='margin-top:14px'>公告 × 形态风险简报："
            "LLM只解释给定事实，引用已按公告白名单校验，不进入主信号。</div>" + "".join(cards)
        )
    return (
        "<details class='card' style='margin-bottom:16px'>"
        f"<summary style='font-size:13px;color:var(--muted)'>AI 决策研究（影子） · {' · '.join(summary)}</summary>"
        f"<div style='margin-top:10px'>{''.join(sections)}</div></details>"
    )


FOCUS_TIER_CLASS = {"值得关注": "tier-hot", "可以留意": "tier-warm",
                    "先观望": "tier-wait", "注意风险": "tier-risk"}
FOCUS_TIER_ORDER = {"值得关注": 0, "可以留意": 1, "先观望": 2, "注意风险": 3}


def _stock_link(code, text=None):
    value = str(code or "")
    label = str(text if text is not None else value)
    url = "https://quantization.onrender.com/?code=" + quote(value, safe="")
    return (f"<a class='stock-link' href='{html.escape(url)}' "
            f"title='打开 {html.escape(value)} 单股研究'>{html.escape(label)}</a>")


def _market_and_kind(row):
    code = str(row.get("stock_code") or "").upper()
    name = str(row.get("stock_name") or "")
    market = str(row.get("market") or "").lower()
    aliases = {"a股": "a_share", "港股": "hk", "美股": "us"}
    market = aliases.get(market, market)
    if market not in ("a_share", "hk", "us"):
        market = "hk" if code.endswith(".HK") else "a_share" if code.endswith((".SZ", ".SH")) else "us"
    if "ETF" in name.upper():
        kind = "etf"
    elif "指数" in name or code in {"000001.SH", "399001.SZ", "399006.SZ"}:
        kind = "index"
    else:
        kind = "stock"
    return market, kind


def _short_term_risks(r):
    return [f for f in (r.get("risk_flags") or [])
            if f.get("category") != "volatility"]


def _focus_tier(r):
    """Attention tier from trend and confirmed-close risk flags, never a trade call."""
    if (r.get("direction") or "").upper() == "DOWN":
        return "注意风险"
    if _short_term_risks(r):
        return "注意风险"
    trend = r.get("trend_ma50")
    gap = r.get("trend_gap")
    if trend is None and gap is not None:
        trend = "up" if gap > 0 else "down"
    if trend == "down":
        return "注意风险"
    if trend == "up" and gap is not None:
        return "值得关注" if (r.get("momentum_20d") or 0) > 0 else "可以留意"
    return "先观望"


def _focus_reason(r):
    """One plain sentence about the past, never a prediction of tomorrow."""
    gap = r.get("trend_gap")
    m20 = r.get("momentum_20d")
    tier = _focus_tier(r)
    if tier == "先观望" or gap is None:
        return "数据不足，暂不判断"
    if tier == "注意风险":
        risks = _short_term_risks(r)
        if risks:
            labels = "、".join(str(f.get("label") or "短期风险") for f in risks[:2])
            if gap > 0:
                return f"中期走势仍偏强，但出现{labels}，短线注意风险"
            return f"出现{labels}，短线注意风险"
        return f"比平均持仓成本低{abs(gap):.0%}，走势偏弱"
    if tier == "值得关注":
        return f"近一个月涨{m20:.0%}，比平均持仓成本高{gap:.0%}，走势偏强"
    if m20 is not None and m20 < 0:
        return f"比平均持仓成本高{gap:.0%}，但近一个月回落{abs(m20):.0%}，强势减弱"
    return "价格站在平均持仓成本上方，走势偏强"


def _focus_market_line(regime):
    markets = (regime or {}).get("markets") or {}
    exposures = _exposure_values(regime)
    all_zero = all(x == 0 for x in exposures)
    if not markets:
        return "市场数据缺失，今天先看风险", [], all_zero
    parts = []
    all_bull_full = True
    for name, m in markets.items():
        exp = float(m.get("suggested_exposure") or 0)
        bull = m.get("regime") == "bull"
        if exp == 0:
            parts.append(f"{name}：偏弱，建议观望")
            all_bull_full = False
        elif bull and exp >= 0.99:
            parts.append(f"{name}：偏强，可正常关注")
        elif bull:
            parts.append(f"{name}：偏强但波动大，宜轻仓")
            all_bull_full = False
        else:
            parts.append(f"{name}：偏弱，宜轻仓或观望")
            all_bull_full = False
    if all_zero:
        headline = "今天整体宜观望，少动为妙"
    elif all_bull_full:
        headline = "今天市场整体偏强"
    else:
        headline = "今天市场有强有弱，区别对待"
    return headline, parts, all_zero


def focus_card(rows, regime, coverage, reference=None, scan_failed=False, stale_date=None,
               review=None):
    """Plain-language daily summary with research status and grouped risks."""
    headline, market_parts, all_zero = _focus_market_line(regime)
    head = ("<div style='font-size:20px;font-weight:700;margin-bottom:8px'>今日关注</div>"
            f"<div style='font-size:15px;line-height:1.8'>{html.escape(headline)}")
    if market_parts:
        head += "<br>" + " · ".join(html.escape(p) for p in market_parts)
    head += "</div>"
    markets = (regime or {}).get("markets") or {}
    exposure_text = " · ".join(
        f"{name} {float(values.get('suggested_exposure') or 0):.0%}"
        for name, values in markets.items()
    )
    status = [f"研究仓位：{'空仓观察' if all_zero else exposure_text or '数据不足'}"]
    expected = (coverage or {}).get("expected", 0)
    if expected:
        status.append(f"数据覆盖 {coverage.get('results', 0)}/{expected}")
    if (coverage or {}).get("review_emitted"):
        status.append(f"复盘 {coverage.get('review_scored', 0)}/{coverage.get('review_scorable', 0)}")
    execution = ((review or {}).get("review") or {}).get("execution") or {}
    if "research_gate_pass" in execution:
        status.append("研究验证：门槛已过，仍需模拟" if execution["research_gate_pass"]
                      else "研究验证：尚未通过")
    head += "<div class='focus-meta'>" + "".join(
        f"<span>{html.escape(text)}</span>" for text in status
    ) + "</div>"
    if stale_date:
        head += (f"<div class='why' style='color:var(--warn);font-size:13px;margin-top:6px'>"
                 f"今天数据没更新成功，下面是 {html.escape(str(stale_date))} 的旧结果，仅供参考。</div>")
    if scan_failed:
        body = "<div class='why' style='font-size:14px;margin-top:10px'>扫描失败，今日无关注列表。</div>"
    elif not rows:
        body = "<div class='why' style='font-size:14px;margin-top:10px'>今日无信号，先观望。</div>"
    else:
        fresh = [r for r in rows
                 if not (reference and r.get("prediction_date")
                         and r["prediction_date"] < reference)]
        watched = []
        for r in fresh:
            tier = _focus_tier(r)
            if tier == "注意风险" or any(
                    f.get("category") == "volatility" for f in r.get("risk_flags") or []):
                continue
            if tier in ("值得关注", "可以留意"):
                watched.append(r)
        watched.sort(key=lambda r: (FOCUS_TIER_ORDER[_focus_tier(r)],
                                    -(r.get("trend_gap") or 0)))
        items = []
        for r in watched[:5]:
            tier = _focus_tier(r)
            code = str(r.get("stock_code") or "")
            name = str(r.get("stock_name") or STOCK_NAMES.get(code) or code)
            items.append(
                f"<div class='focus-item'><span class='imp {FOCUS_TIER_CLASS[tier]}'>{tier}</span>"
                f"<b>{_stock_link(code, name)}</b> <span class='why'>{html.escape(code)}</span>"
                f"<div class='why'>{html.escape(_focus_reason(r))}</div></div>"
            )
        risk_line = ""
        reversal = [r for r in fresh if (r.get("trend_gap") or 0) > 0 and _short_term_risks(r)]
        reversal.sort(key=lambda r: (len(_short_term_risks(r)), r.get("trend_gap") or 0), reverse=True)
        weak = [r for r in fresh if (r.get("direction") or "").upper() == "DOWN"
                or (r.get("trend_gap") is not None and r["trend_gap"] < 0)]
        weak.sort(key=lambda r: r.get("trend_gap") if r.get("trend_gap") is not None else 999)
        high_vol = [r for r in fresh if not _short_term_risks(r)
                    and (r.get("direction") or "").upper() != "DOWN"
                    and any(f.get("category") == "volatility" for f in r.get("risk_flags") or [])]
        high_vol.sort(key=lambda r: r.get("atr_pct") or 0, reverse=True)
        groups = []
        for label, candidates in (("强趋势但短线风险", reversal), ("走势偏弱", weak),
                                  ("高波动", high_vol)):
            if not candidates:
                continue
            names = []
            for r in candidates[:2]:
                name = str(r.get("stock_name") or r.get("stock_code") or "")
                risk_count = len(_short_term_risks(r))
                suffix = f"（{risk_count}项）" if label == "强趋势但短线风险" and risk_count else ""
                names.append(_stock_link(r.get("stock_code"), name + suffix))
            groups.append(f"<div class='risk-group'><b>{label}</b>"
                          f"<div class='risk-stocks'>{'、'.join(names)}</div></div>")
        if groups:
            risk_line = ("<div class='focus-risk'><span class='imp tier-risk'>注意风险</span>"
                         + "".join(groups) + "</div>")
        if watched:
            label = "相对偏强（仅研究排序）" if all_zero else "最近走势偏强"
            watch_block = (f"<div class='why' style='margin:10px 0 6px'>{label}</div>"
                           + "".join(items))
        else:
            watch_block = ("<div class='why' style='margin-top:10px'>"
                           "今日无值得关注的个股。</div>")
        body = (risk_line + watch_block) if all_zero else (watch_block + risk_line)
    if (coverage or {}).get("degraded"):
        body += "<div class='why' style='color:var(--warn)'>数据不完整，仅供参考。</div>"
    legend = ("<div class='why' style='margin-top:10px'>平均持仓成本 ≈ 过去两个多月买入者的平均成本"
              "（近50个交易日均价）；近一个月 = 近20个交易日。</div>")
    footer = ("<div class='why' style='margin-top:8px'>关注度只是研究排序，不是买卖建议。"
              "单日涨跌接近抛硬币，这份强弱排序更适合按月度看。"
              "当前未证明扣费后具有正收益，不构成投资建议。</div>"
              "<div style='margin-top:8px;font-size:12px'>"
              "<a href='#signals-panel' style='color:var(--accent)' data-open-pro>"
              "老用户？展开全部信号 ↓</a></div>")
    return ("<div class='card' style='margin-bottom:16px;border-color:var(--accent)'>"
            + head + body + legend + footer + "</div>")


def build(rows, generated, target, regime=None, commentary=None, signal_stats=None,
          review=None, hk_gap=None, etf_volume=None, reference=None, calendar=None,
          decisions=None, decision_stats=None, news_decisions=None, scan_failed=False,
          fallbacks=None, decision_quality=None, risk_brief=None, market_context=None):
    if not rows:
        if scan_failed:
            table = (
                "<div style='background:#7f1d1d;color:#fecaca;padding:12px 14px;"
                "border-radius:8px;font-size:14px;line-height:1.7'>"
                "⚠️ <b>本次扫描失败</b>：没有读到 signals.json（扫描步骤出错，或数据源全部失效）。"
                "本页的「预测日」与任何个股信号都不可用，请勿据此操作；"
                "可查看 GitHub Actions 运行日志定位原因。</div>"
            )
        else:
            table = ('<p style="color:var(--muted)">今日无信号：扫描正常完成，'
                     '但没有任何股票产生方向（全部为中性或被过滤）。</p>')
    else:
        rows = sorted(rows, key=lambda r: (r.get("trend_gap") if r.get("trend_gap") is not None else -999), reverse=True)
        body = []
        for index, r in enumerate(rows):
            d = (r.get("direction") or "NEUTRAL").upper()
            det = ((r.get("bullish_details") if d == "UP"
                    else r.get("bearish_details") if d == "DOWN" else [])) or []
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
                summary = html.escape(det[0].get("text", "技术原因"))
                factors = f"<details><summary>{summary}</summary>{factors}</details>"
            else:
                factors = ("；".join((r.get("bullish_factors") or [])[:2]) if d == "UP"
                           else "；".join((r.get("bearish_factors") or [])[:2]) if d == "DOWN"
                           else "")
            risks = r.get("risk_flags") or []
            if risks:
                risk_parts = []
                for flag in risks[:6]:
                    age = flag.get("age_sessions", 0)
                    when = str(flag.get("date") or "最近")
                    if age:
                        when += f"（{age}个交易日前）"
                    risk_parts.append(
                        f"<div class='f'><b>{html.escape(str(flag.get('label') or '风险提示'))}</b>"
                        f" <span class='why'>{html.escape(when)}</span>"
                        f"<div class='why'>{html.escape(str(flag.get('detail') or ''))}</div></div>"
                    )
                risk_summary = "、".join(
                    html.escape(str(f.get("label") or "风险提示")) for f in risks[:2]
                )
                factors = (f"<details><summary>短期风险：{risk_summary}</summary>"
                           f"{''.join(risk_parts)}<div class='why'>仅使用已完成收盘K线；"
                           "形态用于风险解释，不改变MA50主方向。</div></details>" + factors)
            code, name = r.get("stock_code", ""), r.get("stock_name", "")
            market, kind = _market_and_kind(r)
            search_text = html.escape(f"{code} {name}".lower(), quote=True)
            code_attr = html.escape(str(code), quote=True)
            name_attr = html.escape(str(name), quote=True)
            top15 = "1" if index < 15 and r.get("trend_gap") is not None else "0"
            rule = r.get("strategy_rule")
            rule_tag = (f"<div style='font-size:11px;color:var(--muted);font-weight:400'>"
                        f"规则 {html.escape(str(rule))}</div>") if rule else ""
            direction = "中期看涨" if (r.get("direction") or "").upper() == "UP" else (
                "中期看跌" if (r.get("direction") or "").upper() == "DOWN" else "中性")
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
            m20_str = f"{m20 * 100:+.1f}%" if m20 is not None else "-"
            m20_cls = "UP" if (m20 or 0) > 0 else "DOWN"
            m20_v = m20 if m20 is not None else -999
            body.append(
                f"<tr class='signal-row' data-market='{market}' data-kind='{kind}'"
                f" data-direction='{d.lower()}' data-risk='{1 if risks else 0}'"
                f" data-top15='{top15}' data-search='{search_text}'>"
                f"<td data-v='{code_attr}'>{_stock_link(code)}</td>"
                f"<td data-v='{name_attr}' class='name'>{_stock_link(code, name)}{stale}</td>"
                f"<td data-v='{DIR_RANK.get(d, 1)}' class='{d}'>{direction}{rule_tag}</td>"
                f"<td data-v='{trend_v}' data-label='MA50' class='{trend_cls}'>{trend_str}</td>"
                f"<td data-v='{m20_v}' data-label='20日动量' class='{m20_cls}'>{m20_str}</td>"
                f"<td class='factors'>{factors}</td></tr>"
            )
        min_samples = (signal_stats or {}).get("min_samples", 30)
        min_sessions = (signal_stats or {}).get("min_sessions", 10)
        gate_label = f"样本 ≥{min_samples} 条且 ≥{min_sessions} 个信号日"
        table = (
            "<div class='signal-toolbar' aria-label='信号筛选'>"
            "<div class='filter-field filter-search'><label for='signal-search'>搜索代码或名称</label>"
            "<input id='signal-search' type='search' placeholder='例如：0100.HK 或 MiniMax' autocomplete='off'></div>"
            "<div class='filter-field'><label for='signal-market'>市场</label><select id='signal-market'>"
            "<option value='all'>全部市场</option><option value='a_share'>A股</option>"
            "<option value='hk'>港股</option><option value='us'>美股</option></select></div>"
            "<div class='filter-field'><label for='signal-view'>方向与研究视图</label><select id='signal-view'>"
            "<option value='all'>全部信号</option><option value='up'>中期看涨</option>"
            "<option value='down'>中期看跌</option><option value='risk'>有风险标记</option>"
            "<option value='top15'>相对强弱前15</option></select></div>"
            "<div class='filter-field'><label for='signal-kind'>类型</label><select id='signal-kind'>"
            "<option value='all'>全部类型</option><option value='stock'>股票</option>"
            "<option value='etf'>ETF</option><option value='index'>指数</option></select></div>"
            "<button id='reset-filters' class='reset-button' type='button'>重置</button></div>"
            f"<div id='filter-count' class='filter-status' role='status' aria-live='polite'>显示 {len(rows)} / {len(rows)} 只</div>"
            "<div class='legend table-hint'>点击代码或名称打开单股研究；短期风险与主要因素可展开。</div>"
            "<details class='methodology' style='margin-bottom:12px'><summary style='cursor:pointer;color:var(--muted);font-size:12px'>"
            "指标、命中率与统计口径</summary><div style='margin-top:10px'>"
            "<div class='legend'>因素重要程度："
            "<span class='imp imp3'>高</span>1 日命中率 ≥55%　"
            "<span class='imp imp2'>中</span>50–55%　"
            "<span class='imp imp1'>低</span>&lt;50%　"
            "（若跑输同期最好恒定方向基线，无论命中率多少一律为低；"
            f"{gate_label}才按实时记录分档，不足则标「启发式」，按 趋势/确认/震荡 分类，仅供参考）</div>"
            "<div class='legend'>个股主方向：统一使用<b>价格 vs 自身 MA50</b>，表示中期趋势基线。"
            "短期风险单独列出高位反转形态、MACD红柱收缩、短期均线与支撑变化；"
            "这些标记只使用已完成收盘K线，不直接改变主方向。ATR只衡量波动风险，不计看跌票；"
            "技术指标按趋势/动量/通道/量价分组，避免同源指标重复计票。</div>"
            "<div class='legend'>2026-12-15 全量 walk-forward 显示，"
            "A 股每股历史最佳规则反而低 0.10 个百分点，已改为固定 MA50 基线；当前未证明扣费后具有正收益。"
            "<b>ML 模型已从方向路径移除</b>（实测约 50%，≈抛硬币），信号一致或高置信筛选也未能稳定提高命中率。"
            "请勿把任何「置信度/趋势强度」当作上涨概率。</div>"
            f"{ledger_note(signal_stats)}{trend_baseline_warning(signal_stats)}"
            "<div class='legend'>「实时记录 1 日命中率」= 该指标实际发出的历史信号方向与次日收盘到收盘涨跌一致的比例，"
            f"来自持久化信号台账（{gate_label}才显示命中率，95%CI 按信号日聚类计算；不含交易成本，也不是可执行收益）。"
            "标「滞后」的行数据未更新到最新收盘，其预测日早于基准，不作为当日参考。</div>"
            "<div class='legend'>「相对强弱前15」按收盘价相对自身 MA50 的偏离排序，不是上涨概率；"
            "横截面研究的排序力主要体现在月级，样本有幸存者偏差。</div></div></details>"
            "<table id='signals'><thead><tr>"
            "<th data-i='0' aria-sort='none'><button class='sort-button' type='button'>代码 <span class='sort-icon' aria-hidden='true'>⇅</span></button></th>"
            "<th data-i='1' aria-sort='none'><button class='sort-button' type='button'>名称 <span class='sort-icon' aria-hidden='true'>⇅</span></button></th>"
            "<th data-i='2' aria-sort='none'><button class='sort-button' type='button'>MA50方向 <span class='sort-icon' aria-hidden='true'>⇅</span></button></th>"
            "<th data-i='3' aria-sort='descending'><button class='sort-button' type='button'>趋势方向（vs MA50） <span class='sort-icon' aria-hidden='true'>↓</span></button></th>"
            "<th data-i='4' aria-sort='none'><button class='sort-button' type='button'>20日动量 <span class='sort-icon' aria-hidden='true'>⇅</span></button></th>"
            "<th>主要因素</th>"
            "</tr></thead><tbody>" + "".join(body) + "</tbody></table>"
            "<div id='no-filter-results' class='no-results' hidden>没有符合当前条件的信号，请调整筛选。</div>"
        )
    fallbacks = fallbacks or {}
    coverage = _coverage(rows, regime, review)
    if fallbacks:
        coverage["degraded"] = True
    signals_stale = fallbacks.get("signals")
    stale_banner = ""
    if signals_stale:
        stale_banner = (
            "<div style='background:rgba(240,185,11,.15);border:1px solid var(--warn);"
            "color:var(--warn);padding:10px 14px;border-radius:8px;margin:0 0 12px;"
            "font-size:13px;line-height:1.7'>⚠️ 今日更新失败：以下为 "
            f"{html.escape(str(signals_stale))} 快照，非今日信号，请勿据此操作。</div>"
        )
    decision_note = (_stale_note("decisions", fallbacks)
                     or _stale_note("decision_stats", fallbacks)
                     or _stale_note("news_decisions", fallbacks)
                     or _stale_note("decision_quality", fallbacks)
                     or _stale_note("risk_brief", fallbacks))
    return TEMPLATE.format(date=generated[:10], generated=generated,
                           target=target or "-",
                           table=_stale_note("signal_stats", fallbacks) + table,
                           reference=reference or "-",
                           stale_banner=stale_banner,
                           focus=focus_card(rows, regime, coverage, reference, scan_failed,
                                            stale_date=signals_stale, review=review),
                           regime=_stale_note("regime", fallbacks) + regime_card(regime),
                           commentary=_stale_note("commentary", fallbacks)
                           + commentary_card(commentary),
                           market_context=_stale_note("market_context", fallbacks)
                           + market_context_card(market_context),
                           decision_research=decision_note + decision_research_card(
                               decisions, decision_stats, news_decisions, rows,
                               decision_quality, risk_brief),
                           review=_stale_note("review", fallbacks) + review_card(review),
                           hk_gap=_stale_note("hk_gap", fallbacks) + hk_gap_card(hk_gap),
                           etf_volume=_stale_note("etf_volume", fallbacks) + etf_volume_card(etf_volume),
                           calendar=_stale_note("calendar", fallbacks) + calendar_card(calendar))


def main():
    if len(sys.argv) < 3:
        print("Usage: build_report.py signals.json output_dir/")
        sys.exit(1)
    src, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
    rows, scan_ok = read_signals(src)

    cst = timezone(timedelta(hours=8))
    now = datetime.now(cst)
    generated = now.strftime("%Y-%m-%d %H:%M")
    fallbacks = {}
    if not scan_ok:
        snap = _fallback_snapshot("signals", generated[:10], SIGNALS_FALLBACK_MAX_DAYS)
        if snap:
            rows = [r for r in snap["payload"]
                    if isinstance(r, dict) and "error" not in r]
            fallbacks["signals"] = snap["date"]
            print(f"warning: scan failed; republishing signals snapshot {snap['date']}",
                  file=sys.stderr)
    # Data-driven anchor: the freshest bar any source returned. Clock-independent
    # (CI runner clocks can skew); pre-open runs all agree on yesterday's close.
    reference = max((r.get("prediction_date", "") for r in rows), default="")
    targets = sorted({r["target_date"] for r in rows if r.get("target_date")})
    target = (targets[0] if len(targets) == 1 else
              f"{targets[0]} 至 {targets[-1]}" if targets else "")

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
    decisions = None
    if len(sys.argv) >= 11:
        try:
            decisions = json.loads(Path(sys.argv[10]).read_text(encoding="utf-8"))
        except Exception as e:
            print(f"warning: could not read decisions ({e})", file=sys.stderr)
    decision_stats = None
    if len(sys.argv) >= 12:
        try:
            decision_stats = json.loads(Path(sys.argv[11]).read_text(encoding="utf-8"))
        except Exception as e:
            print(f"warning: could not read decision stats ({e})", file=sys.stderr)
    news_decisions = None
    if len(sys.argv) >= 13:
        try:
            news_decisions = json.loads(Path(sys.argv[12]).read_text(encoding="utf-8"))
        except Exception as e:
            print(f"warning: could not read news decisions ({e})", file=sys.stderr)
    decision_quality = None
    if len(sys.argv) >= 14:
        try:
            decision_quality = json.loads(Path(sys.argv[13]).read_text(encoding="utf-8"))
        except Exception as e:
            print(f"warning: could not read decision quality ({e})", file=sys.stderr)
    risk_brief = None
    if len(sys.argv) >= 15:
        try:
            risk_brief = json.loads(Path(sys.argv[14]).read_text(encoding="utf-8"))
        except Exception as e:
            print(f"warning: could not read risk brief ({e})", file=sys.stderr)
    market_context = None
    if len(sys.argv) >= 16:
        try:
            market_context = json.loads(Path(sys.argv[15]).read_text(encoding="utf-8"))
        except Exception as e:
            print(f"warning: could not read market context ({e})", file=sys.stderr)
    payloads = {"regime": regime, "commentary": commentary, "signal_stats": signal_stats,
                "review": review, "hk_gap": hk_gap, "etf_volume": etf_volume,
                "calendar": calendar, "decisions": decisions,
                "decision_stats": decision_stats, "news_decisions": news_decisions,
                "decision_quality": decision_quality, "risk_brief": risk_brief,
                "market_context": market_context}
    for kind in list(payloads):
        if payloads[kind] is None:
            snap = _fallback_snapshot(kind, generated[:10])
            if snap:
                payloads[kind] = snap["payload"]
                fallbacks[kind] = snap["date"]
    coverage = _coverage(rows, payloads["regime"], payloads["review"])
    if fallbacks:
        coverage["degraded"] = True
    (out_dir / "index.html").write_text(
        build(rows, generated, target, payloads["regime"], payloads["commentary"],
              payloads["signal_stats"], payloads["review"], payloads["hk_gap"],
              payloads["etf_volume"], reference, payloads["calendar"],
              payloads["decisions"], payloads["decision_stats"],
              payloads["news_decisions"],
              scan_failed=not scan_ok and "signals" not in fallbacks,
              fallbacks=fallbacks,
              decision_quality=payloads["decision_quality"],
              risk_brief=payloads["risk_brief"],
              market_context=payloads["market_context"]),
        encoding="utf-8"
    )
    share = Path(__file__).parent.parent / "assets" / "share.png"
    if share.exists():  # dark share card so WeChat previews are not a white box
        (out_dir / "share.png").write_bytes(share.read_bytes())
    # Machine-readable twin of the page. Pages sends Access-Control-Allow-Origin: *,
    # so other apps (including browser JS) can GET this cross-origin.
    (out_dir / "api.json").write_text(
        json.dumps({"generated": generated, "target": target,
                    "data_date": reference,
                    "status": ("scan_failed" if (not scan_ok and "signals" not in fallbacks)
                               else "fallback" if fallbacks
                               else "no_signals" if not rows
                               else "degraded" if coverage["degraded"] else "ok"),
                    "fallbacks": fallbacks,
                    "coverage": coverage,
                    "regime": payloads["regime"], "commentary": payloads["commentary"],
                    "signal_stats": payloads["signal_stats"],
                    "review": (payloads["review"] or {}).get("review"),
                    "hk_gap": payloads["hk_gap"], "etf_volume": payloads["etf_volume"],
                    "calendar": payloads["calendar"], "decisions": payloads["decisions"],
                    "decision_stats": payloads["decision_stats"],
                    "news_decisions": payloads["news_decisions"],
                    "decision_quality": payloads["decision_quality"],
                    "risk_brief": payloads["risk_brief"],
                    "market_context": payloads["market_context"],
                    "results": rows}, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"Report written: {out_dir / 'index.html'} ({len(rows)} signals) + api.json")
    if os.environ.get("SUPABASE_URL") and os.environ.get("SUPABASE_KEY"):
        from src.data_providers.supabase_store import save_snapshot
        day = generated[:10]
        for kind in ("regime", "commentary", "signal_stats", "review",
                     "hk_gap", "etf_volume", "calendar", "decision_stats"):
            # Never re-save a fallback payload as today's snapshot: that would
            # launder stale data into a fresh date and defeat the age gate.
            if kind in fallbacks:
                continue
            try:
                save_snapshot(kind, payloads[kind], date=day)
            except Exception as e:
                print(f"warning: snapshot {kind} failed: {e}", file=sys.stderr)


if __name__ == "__main__":
    main()
