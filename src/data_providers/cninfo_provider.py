"""CNINFO listed-company disclosures for A-shares and Hong Kong stocks."""

from datetime import datetime, timedelta, timezone

import requests

from .api_cache import cached_json

CNINFO_URL = "https://www.cninfo.com.cn/new/hisAnnouncement/query"
IMPORTANT_KEYWORDS = (
    "业绩", "業績", "盈利", "利润", "利潤", "分红", "分紅", "股息", "回购", "回購",
    "增持", "减持", "減持", "配股", "配售", "供股", "增发", "增發", "诉讼", "訴訟",
    "风险", "風險", "退市", "停牌", "复牌", "復牌", "收购", "收購", "合并", "合併",
    "重组", "重組", "赎回", "贖回", "立案", "调查", "調查", "警告",
)


def _prioritize(rows, limit):
    rows = [row for row in rows if row.get("title") and row.get("url")]
    rows.sort(key=lambda row: row["date"], reverse=True)
    rows.sort(key=lambda row: not any(word in row["title"] for word in IMPORTANT_KEYWORDS))
    return rows[:limit]


def _fetch_disclosures(stock_code, days, limit):
    code = stock_code.split(".")[0]
    if stock_code.endswith(".HK"):
        code = code.zfill(5)
        org_id, column = f"gshk00{code}", "hke"
    else:
        exchange = "h" if stock_code.endswith(".SH") else "z"
        org_id, column = f"gss{exchange}0{code}", "szse"
    end = datetime.now(timezone(timedelta(hours=8)))
    payload = {
        "pageNum": "1", "pageSize": "30", "column": column, "tabName": "fulltext",
        "plate": "", "stock": f"{code},{org_id}", "searchkey": "", "secid": "",
        "category": "", "trade": "",
        "seDate": f"{(end - timedelta(days=days)):%Y-%m-%d}~{end:%Y-%m-%d}",
        "sortName": "", "sortType": "", "isHLtitle": "true",
    }
    response = requests.post(
        CNINFO_URL, data=payload, timeout=30,
        headers={"User-Agent": "Mozilla/5.0", "Referer": "https://www.cninfo.com.cn/"},
    )
    response.raise_for_status()
    announcements = response.json().get("announcements") or []
    rows = []
    for item in announcements:
        if item.get("secCode") != code:
            continue
        timestamp = item.get("announcementTime")
        date = (datetime.fromtimestamp(timestamp / 1000, timezone(timedelta(hours=8)))
                .strftime("%Y-%m-%d")) if timestamp else end.strftime("%Y-%m-%d")
        rows.append({
            "date": date,
            "code": stock_code,
            "title": item.get("announcementTitle"),
            "url": f"https://static.cninfo.com.cn/{item.get('adjunctUrl') or ''}",
            "source": "cninfo",
            "summary": item.get("secName") or "",
        })
    return _prioritize(rows, limit)


def fetch_disclosures(stock_code, days=3, limit=3):
    """Return recent disclosures, preferring a same-day Supabase cache entry."""
    day = datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%d")
    return cached_json(
        "cninfo", f"{stock_code}:{days}:{limit}:{day}", 12 * 3600,
        lambda: _fetch_disclosures(stock_code, days, limit),
    )
