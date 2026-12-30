"""Free public disclosures and HKMA liquidity providers."""

import json
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).parent.parent))

from scripts import news_ingest
from src.data_providers.cninfo_provider import fetch_disclosures
from src.data_providers.hkma_provider import fetch_liquidity


class TestCninfoProvider(unittest.TestCase):
    @staticmethod
    def _response(rows):
        response = mock.MagicMock()
        response.json.return_value = {"announcements": rows}
        return response

    def test_hk_code_and_material_event_priority(self):
        rows = [
            {"secCode": "00700", "secName": "腾讯控股", "announcementTime": 1797400000000,
             "announcementTitle": "董事会会议", "adjunctUrl": "board.PDF"},
            {"secCode": "00700", "secName": "腾讯控股", "announcementTime": 1797300000000,
             "announcementTitle": "盈利警告", "adjunctUrl": "warning.PDF"},
        ]
        with mock.patch("src.data_providers.cninfo_provider.requests.post",
                        return_value=self._response(rows)) as post:
            result = fetch_disclosures("0700.HK", limit=1)
        self.assertEqual(post.call_args.kwargs["data"]["stock"], "00700,gshk0000700")
        self.assertEqual(result[0]["title"], "盈利警告")
        self.assertEqual(result[0]["url"], "https://static.cninfo.com.cn/warning.PDF")

    def test_a_share_org_id_and_market(self):
        rows = [{"secCode": "600036", "secName": "招商银行",
                 "announcementTime": 1797400000000, "announcementTitle": "赎回公告",
                 "adjunctUrl": "a.PDF"}]
        with mock.patch("src.data_providers.cninfo_provider.requests.post",
                        return_value=self._response(rows)) as post:
            result = fetch_disclosures("600036.SH")
        self.assertEqual(post.call_args.kwargs["data"]["stock"], "600036,gssh0600036")
        self.assertEqual(post.call_args.kwargs["data"]["column"], "szse")
        self.assertEqual(result[0]["code"], "600036.SH")


class TestHkmaProvider(unittest.TestCase):
    def test_parses_latest_values_and_daily_changes(self):
        response = mock.MagicMock()
        response.json.return_value = {
            "header": {"success": True},
            "result": {"records": [
                {"end_of_date": "2026-12-15", "hibor_overnight": 2.89,
                 "hibor_fixing_1m": 3.74482, "disc_win_base_rate": 4.5,
                 "closing_balance": 54065},
                {"end_of_date": "2026-12-14", "hibor_fixing_1m": 3.7125,
                 "closing_balance": 54000},
            ]},
        }
        with mock.patch("src.data_providers.hkma_provider.requests.get", return_value=response):
            result = fetch_liquidity()
        self.assertEqual(result["data_date"], "2026-12-15")
        self.assertAlmostEqual(result["hibor_1m_change"], 0.03232)
        self.assertEqual(result["aggregate_balance_change_hkd_mn"], 65)


class TestNewsIngest(unittest.TestCase):
    def test_tavily_news_limits_results_to_the_past_week(self):
        response = mock.MagicMock()
        response.read.return_value = b'{"results": []}'
        response.__enter__.return_value = response
        with mock.patch("scripts.news_ingest.urllib.request.urlopen", return_value=response) as urlopen:
            news_ingest.tavily_news("A股 市场", "key")
        body = json.loads(urlopen.call_args.args[0].data)
        self.assertEqual(body["topic"], "news")
        self.assertEqual(body["time_range"], "week")

    def test_external_news_uses_actual_published_date_when_available(self):
        self.assertEqual(news_ingest._published_day("2026-12-29T15:30:00", "2026-12-30"),
                         "2026-12-29")
        self.assertEqual(news_ingest._published_day(None, "2026-12-30"), "2026-12-30")

    def test_watchlist_excludes_indices_and_etfs(self):
        codes = news_ingest._company_codes()
        self.assertIn("600036.SH", codes)
        self.assertIn("0700.HK", codes)
        self.assertNotIn("000001.SH", codes)
        self.assertNotIn("513500.SH", codes)

    def test_news_upsert_uses_business_key(self):
        row = {"date": "2026-12-16", "code": "600036.SH", "title": "公告",
               "url": "https://example", "source": "cninfo", "summary": ""}
        with mock.patch.object(news_ingest, "_company_codes", return_value=["600036.SH"]), \
             mock.patch.object(news_ingest, "fetch_disclosures", return_value=[row]), \
             mock.patch.object(news_ingest, "upsert_rows", return_value=1) as upsert, \
             mock.patch.dict(os.environ, {"TAVILY_API_KEY": "", "FINNHUB_API_KEY": ""}), \
             mock.patch.object(sys, "argv", ["news_ingest.py"]):
            news_ingest.main()
        self.assertEqual(upsert.call_args.kwargs["on_conflict"], "date,code,title")

    def test_disclosure_ingest_stops_after_three_failures(self):
        with mock.patch.object(news_ingest, "_company_codes", return_value=["A", "B", "C", "D"]), \
             mock.patch.object(news_ingest, "fetch_disclosures", side_effect=RuntimeError("down")) as fetch, \
             mock.patch.dict(os.environ, {"TAVILY_API_KEY": "", "FINNHUB_API_KEY": ""}), \
             mock.patch.object(sys, "argv", ["news_ingest.py"]):
            news_ingest.main()
        self.assertEqual(fetch.call_count, 3)


if __name__ == "__main__":
    unittest.main()
