"""Failed runs must republish the last good snapshot, loudly labeled stale."""

import json
import os
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).parent.parent))

from scripts import build_report, scan
from src.data_providers import supabase_store

CST = timezone(timedelta(hours=8))
ENV = {"SUPABASE_URL": "https://example", "SUPABASE_KEY": "key"}
ROWS = [{"stock_code": "0700.HK", "stock_name": "腾讯控股", "direction": "UP",
         "trend_ma50": "up", "trend_gap": 0.12, "momentum_20d": 0.08,
         "prediction_date": "2026-12-22", "target_date": "2026-12-23"}]


def _day(offset):
    return (datetime.now(CST) + timedelta(days=offset)).strftime("%Y-%m-%d")


class TestLoadSnapshot(unittest.TestCase):
    def test_query_orders_desc_with_single_page_limit(self):
        row = {"date": "2026-12-22", "payload": ROWS}
        with mock.patch.object(supabase_store, "get_rows", return_value=[row]) as get:
            snap = supabase_store.load_snapshot("signals")
        query = get.call_args.args[1]
        self.assertIn("kind=eq.signals", query)
        self.assertIn("order=date.desc", query)
        self.assertIn("limit=1", query)
        self.assertEqual(snap["payload"], ROWS)

    def test_before_filter_and_empty_result(self):
        with mock.patch.object(supabase_store, "get_rows", return_value=[]) as get:
            self.assertIsNone(supabase_store.load_snapshot("regime", before="2026-12-23"))
        self.assertIn("date=lt.2026-12-23", get.call_args.args[1])


class TestSignalsFallback(unittest.TestCase):
    def _run(self, tmp, snapshots):
        out = Path(tmp) / "site"

        def load(kind, before=None):
            if kind in snapshots:
                date, payload = snapshots[kind]
                return {"date": date, "payload": payload}
            return None

        argv = ["build_report.py", str(Path(tmp) / "missing-signals.json"), str(out)]
        with mock.patch.dict(os.environ, ENV), \
             mock.patch.object(supabase_store, "load_snapshot", side_effect=load), \
             mock.patch.object(supabase_store, "save_snapshot") as save, \
             mock.patch.object(sys, "argv", argv):
            build_report.main()
        return out, save

    def test_fresh_snapshot_republished_with_stale_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            out, save = self._run(tmp, {"signals": (_day(-1), ROWS)})
            page = (out / "index.html").read_text(encoding="utf-8")
            api = json.loads((out / "api.json").read_text(encoding="utf-8"))
        self.assertIn("今日更新失败", page)
        self.assertIn("快照，非今日信号，请勿据此操作", page)
        self.assertIn("今天数据没更新成功", page)
        self.assertIn("<table id='signals'>", page)
        self.assertNotIn("本次扫描失败", page)
        self.assertEqual(api["status"], "fallback")
        self.assertEqual(api["fallbacks"]["signals"], _day(-1))
        self.assertTrue(api["coverage"]["degraded"])
        self.assertEqual(len(api["results"]), 1)
        kinds = [c.args[0] for c in save.call_args_list]
        self.assertNotIn("signals", kinds)
        focus = page[:page.index("<details id='pro-section'>")]
        for term in ("MA50", "均线", "RankIC", "Sharpe", "bp", "95%CI",
                     "量比", "HIBOR", "置信度"):
            self.assertNotIn(term, focus)

    def test_overage_snapshot_keeps_scan_failure_page(self):
        with tempfile.TemporaryDirectory() as tmp:
            out, _ = self._run(tmp, {"signals": (_day(-8), ROWS)})
            page = (out / "index.html").read_text(encoding="utf-8")
            api = json.loads((out / "api.json").read_text(encoding="utf-8"))
        self.assertIn("本次扫描失败", page)
        self.assertEqual(api["status"], "scan_failed")
        self.assertEqual(api["fallbacks"], {})

    def test_successful_empty_scan_does_not_fall_back(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "signals.json").write_text("[]", encoding="utf-8")
            out = d / "site"
            with mock.patch.dict(os.environ, ENV), \
                 mock.patch.object(supabase_store, "load_snapshot",
                                   return_value=None) as load, \
                 mock.patch.object(supabase_store, "save_snapshot"), \
                 mock.patch.object(sys, "argv",
                                   ["build_report.py", str(d / "signals.json"), str(out)]):
                build_report.main()
            api = json.loads((out / "api.json").read_text(encoding="utf-8"))
        self.assertEqual(api["status"], "no_signals")
        self.assertNotIn("signals", [c.args[0] for c in load.call_args_list])

    def test_regime_fallback_labels_card_and_skips_resave(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "signals.json").write_text(json.dumps(ROWS), encoding="utf-8")
            out = d / "site"
            regime_payload = {"markets": {"港股": {
                "regime": "bear", "suggested_exposure": 0.0}}}

            def load(kind, before=None):
                return ({"date": _day(-1), "payload": regime_payload}
                        if kind == "regime" else None)

            argv = ["build_report.py", str(d / "signals.json"), str(out),
                    str(d / "missing-regime.json")]
            with mock.patch.dict(os.environ, ENV), \
                 mock.patch.object(supabase_store, "load_snapshot", side_effect=load), \
                 mock.patch.object(supabase_store, "save_snapshot") as save, \
                 mock.patch.object(sys, "argv", argv):
                build_report.main()
            page = (out / "index.html").read_text(encoding="utf-8")
            api = json.loads((out / "api.json").read_text(encoding="utf-8"))
        self.assertIn("今日更新失败，此为", page)
        self.assertIn("Watchlist 篮子状态", page)
        self.assertEqual(api["status"], "fallback")
        self.assertEqual(api["fallbacks"], {"regime": _day(-1)})
        kinds = [c.args[0] for c in save.call_args_list]
        self.assertNotIn("regime", kinds)
        self.assertIn("commentary", kinds)

    def test_without_env_no_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "site"
            with mock.patch.dict(os.environ, {"SUPABASE_URL": "", "SUPABASE_KEY": ""}), \
                 mock.patch.object(supabase_store, "load_snapshot") as load, \
                 mock.patch.object(sys, "argv",
                                   ["build_report.py", str(Path(tmp) / "missing.json"), str(out)]):
                build_report.main()
            api = json.loads((out / "api.json").read_text(encoding="utf-8"))
        load.assert_not_called()
        self.assertEqual(api["status"], "scan_failed")


class TestScanSnapshotGuard(unittest.TestCase):
    def _scan(self, results, zone=None):
        argv = ["scan.py", "--output", "json", "--top", "100"]
        if zone:
            argv += ["--zone", zone]
        with mock.patch.dict(os.environ, ENV), \
             mock.patch.object(scan, "load_watchlist", return_value=["0700.HK"]), \
             mock.patch.object(scan, "scan_stocks", return_value=results), \
             mock.patch.object(supabase_store, "save_snapshot") as save, \
             mock.patch.object(sys, "argv", argv):
            scan.main()
        return save

    def test_empty_results_never_overwrite_snapshot(self):
        self._scan([]).assert_not_called()

    def test_zone_scan_does_not_overwrite_full_snapshot(self):
        self._scan(ROWS, zone="hk").assert_not_called()

    def test_full_scan_persists_signals(self):
        save = self._scan(ROWS)
        save.assert_called_once()
        self.assertEqual(save.call_args.args[0], "signals")
        self.assertEqual(save.call_args.args[1], ROWS)


if __name__ == "__main__":
    unittest.main()
