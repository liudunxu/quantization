#!/usr/bin/env python3
"""Build a static HTML signal report from scan.py JSON output.

Used by the GitHub Actions daily workflow to publish GitHub Pages.
Usage: python scripts/build_report.py signals.json output_dir/
"""

import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

TEMPLATE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>每日股票信号 - {date}</title>
<style>
  :root {{ --bg:#0f1419; --card:#1a2129; --border:#2a3441; --text:#e6e9ed;
           --muted:#8b98a5; --up:#f6465d; --down:#2ebd85; }}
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
  .factors {{ font-size:12px; color:var(--muted); max-width:340px; }}
  footer {{ color:var(--muted); font-size:12px; text-align:center; margin:20px 0; }}
</style>
</head>
<body>
<div class="container">
  <h1>📈 每日股票信号</h1>
  <div class="sub">生成时间：{generated}（北京时间）· 预测窗口终点：{target} ·
    基于各股最新收盘预测未来数个交易日累计方向（非当日）· 置信度为加权占比校准值，仅供研究参考，不构成投资建议</div>
  <div class="card">
    {table}
  </div>
  <footer>由 GitHub Actions 每日自动生成 · 点击表头排序 · 交互式查询见项目 README</footer>
</div>
<script>
(function() {{
  const table = document.querySelector('table');
  if (!table) return;
  const ths = table.querySelectorAll('th[data-i]');
  let sortI = 3, desc = true;  // 默认: 置信度降序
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
    else {{ sortI = i; desc = (i === 2 || i === 3 || i === 4); }}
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


def build(rows, generated, target):
    if not rows:
        table = '<p style="color:var(--muted)">今日无信号（扫描失败或全部为中性）。</p>'
    else:
        rows = sorted(rows, key=lambda r: r.get("confidence", 0), reverse=True)
        body = []
        dir_rank = {"UP": 2, "NEUTRAL": 1, "DOWN": 0}
        for r in rows:
            d = (r.get("direction") or "NEUTRAL").upper()
            conf = r.get("confidence", 0)
            price = r.get("current_price")
            price_str = f"{price:.2f}" if price is not None else "-"
            factors = "；".join((r.get("bullish_factors") or [])[:2]) if d == "UP" \
                else "；".join((r.get("bearish_factors") or [])[:2])
            code, name = r.get("stock_code", ""), r.get("stock_name", "")
            target = r.get("target_date", "")
            body.append(
                f"<tr><td data-v='{code}'>{code}</td>"
                f"<td data-v='{name}'>{name}</td>"
                f"<td data-v='{dir_rank.get(d, 1)}' class='{d}'>{dir_text(d)}</td>"
                f"<td data-v='{conf}'>{conf:.0%}</td>"
                f"<td data-v='{price if price is not None else -1}'>{price_str}</td>"
                f"<td data-v='{target}'>{target}</td>"
                f"<td class='factors'>{factors}</td></tr>"
            )
        table = (
            "<table><thead><tr>"
            "<th data-i='0'>代码</th><th data-i='1'>名称</th>"
            "<th data-i='2'>方向</th><th data-i='3'>置信度</th>"
            "<th data-i='4'>现价</th><th data-i='5'>预测至</th>"
            "<th>主要因素</th>"
            "</tr></thead><tbody>" + "".join(body) + "</tbody></table>"
        )
    return TEMPLATE.format(date=generated[:10], generated=generated,
                           target=target or "-", table=table)


def main():
    if len(sys.argv) < 3:
        print("Usage: build_report.py signals.json output_dir/")
        sys.exit(1)
    src, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
    try:
        text = src.read_text(encoding="utf-8")
        try:
            rows = json.loads(text)
        except json.JSONDecodeError:
            # Tolerate stray library prints around the JSON array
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
    rows = [r for r in rows if isinstance(r, dict) and "error" not in r]

    cst = timezone(timedelta(hours=8))
    generated = datetime.now(cst).strftime("%Y-%m-%d %H:%M")
    target = max((r.get("target_date", "") for r in rows), default="")

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "index.html").write_text(
        build(rows, generated, target), encoding="utf-8"
    )
    print(f"Report written: {out_dir / 'index.html'} ({len(rows)} signals)")


if __name__ == "__main__":
    main()
