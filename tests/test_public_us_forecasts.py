from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from agent.analysis import write_log
from agent.us_forecast import VERSION, forecast_path, settle_forecasts
from evals.experiments import canonical_hash
from evals.public_reports import build_site, validate_archive_file
from evals.public_us_forecasts import (DIRECTORY, export_public_us, latest_us_reports, public_us_filename,
                                       validate_public_us)
from scripts.publish_reports import sync_us
from servers.us_research_sources import BACKUP_PRICE_SOURCE, PRICE_SOURCE


class PublicUSForecastTests(unittest.TestCase):
    def save_forecast(self, logs, source=PRICE_SOURCE):
        target = "2026-11-27"
        refs = {symbol: {"close": price, "baseline_direction": "up"}
                for symbol, price in (("NVDA", 150), ("AMD", 400), ("MSFT", 490))}
        frozen = {"protocol": VERSION, "target_session": target, "reference_session": "2026-11-25",
                  "information_cutoff_at": target + "T08:00:00-05:00",
                  "target_open_at": target + "T09:30:00-05:00",
                  "target_close_at": target + "T13:00:00-05:00", "horizon_days": 1, "references": refs}
        dataset = {"news_screen": {"forecast": frozen, "private_payload": "not-for-publication"},
                   "snapshot": [{"symbol": s, "close": r["close"], "data_source": source} for s, r in refs.items()]}
        report = {"us_forecast": {**frozen, "locked_at": target + "T08:05:00-05:00"}, "market": "us",
                  "execution_mode": "shadow", "execution": {"orders_submitted": 0},
                  "input_dataset": dataset, "dataset_fingerprint": canonical_hash(dataset), "data_sources": [source],
                  "graph": {"status": "analysis_complete"}, "agent_sdk": {"budget": {"usage_complete": True}},
                  "predictions": [{"symbol": s, "direction": "down", "confidence": .6,
                                   "rationale": "not-for-publication"} for s in refs]}
        write_log(forecast_path(target, logs), report)
        return target

    def add_research(self, logs, target):
        path = forecast_path(target, logs)
        doc = json.loads(path.read_text(encoding="utf-8"))
        data = doc["input_dataset"]
        event = {"source": "NVIDIA Blog", "url": "https://blogs.nvidia.com/blog/quarter/",
                 "data_quality": "live", "symbol": "NVDA", "published_at": "2026-11-25T10:00:00-05:00",
                 "first_seen_at": "2026-11-26T10:00:00-05:00", "summary": "private-body"}
        news = data["news_screen"]
        news.update(ok=True, offline=False, information_cutoff_at=news["forecast"]["information_cutoff_at"],
                    forecast_feedback={"sample_count": 6, "calibration_review": {"status": "insufficient_data"}},
                    candidates=[{"symbol": "NVDA", "top_events": [event,
                                 {**event, "url": event["url"] + "?token=private"},
                                 {**event, "first_seen_at": target + "T10:00:00-05:00"}]},
                                {"symbol": "AMD", "top_events": []}, {"symbol": "MSFT", "top_events": []}])
        for row in data["snapshot"]:
            row.update(change_pct=-1.5, ma5=150, ma20=160, ma60=165, rsi14=50, date="2026-11-25")
        doc["dataset_fingerprint"] = canonical_hash(data)
        doc["predictions"][0]["rationale"] = f"观察{target}收盘方向：低于MA20，但存在反弹风险。"
        doc["predictions"][1]["rationale"] = "本机文件 C:/private/secret"
        write_log(path, doc)

    def test_brief_is_allowlisted_and_only_adds_verified_content(self):
        with TemporaryDirectory() as folder:
            logs = Path(folder)
            target = self.save_forecast(logs)
            archive, outcomes = logs / "export", logs / "scores"
            legacy, = export_public_us(archive, logs, outcomes)
            self.add_research(logs, target)
            daily, = export_public_us(archive, logs, outcomes)
            items = daily["research"]["items"]
            self.assertEqual(len(items[0]["releases"]), 1)
            self.assertEqual(items[0]["note"], "低于MA20，但存在反弹风险。")
            self.assertIsNone(items[1]["note"])
            self.assertNotIn(b"private", validate_public_us(daily))
            for order in ([legacy, daily], [daily, legacy]):
                self.assertEqual(latest_us_reports(order), [daily])
            for key, value in [("raw_news", "private"), ("note", "</script>"), ("ma20", -1)]:
                bad = deepcopy(daily)
                bad["research"]["items"][0][key] = value
                with self.assertRaises(ValueError):
                    validate_public_us(bad)
            for key, value in [("url", "https://blogs.nvidia.com@evil.example/blog/post/"),
                               ("url", "https://blogs.nvidia.com/blog/post/?token=private"),
                               ("published_at", target + "T15:00:00-05:00")]:
                bad = deepcopy(daily)
                bad["research"]["items"][0]["releases"][0][key] = value
                with self.assertRaises(ValueError):
                    validate_public_us(bad)
            bad = deepcopy(daily)
            bad["research"]["samples"] += 1
            with self.assertRaises(ValueError):
                latest_us_reports([daily, bad])

    def test_home_defaults_to_newest_target_and_shows_last_actuals(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            target = self.save_forecast(root)
            self.add_research(root, target)
            source, scores, site = root / "archive", root / "scores", root / "site"
            histories = {s: [{"date": target, "close": price}]
                         for s, price in (("NVDA", 149), ("AMD", 399), ("MSFT", 491))}
            settle_forecasts(histories, target + "T14:30:00-05:00", log_dir=root, outcomes=scores)
            first, = export_public_us(source, root, scores)
            original = build_site(source, site)
            later = deepcopy(first)
            later.update(target_session="2026-11-30", target_open_at="2026-11-30T09:30:00-05:00",
                         target_close_at="2026-11-30T16:00:00-05:00", locked_at="2026-11-30T06:00:00-05:00",
                         score_observed_at=None, score_source=None, horizon_days=2)
            later["rows"][0]["prediction"] = "up"
            for row in later["rows"]:
                row["target_close"] = None
            (source / DIRECTORY / public_us_filename(later)).write_bytes(validate_public_us(later))
            manifest = build_site(source, site)
            self.assertNotEqual(original["us_revision"], manifest["us_revision"])
            html = (site / "index.html").read_text(encoding="utf-8")
            self.assertEqual(html, (site / "us.html").read_text(encoding="utf-8"))
            self.assertIn('<article data-day="2026-11-30">', html)
            self.assertIn('<article data-day="2026-11-27" hidden>', html)
            self.assertIn("看跌 → 看涨", html)
            self.assertIn("最近已评分", html)
            self.assertIn("模型命中 2/3", html)
            self.assertIn("低于MA20", html)
            self.assertIn("cn.html", html)
            self.assertTrue((site / "cn.html").exists())
            self.assertNotIn("private", html)
            changed = deepcopy(first)
            changed["rows"][0]["target_close"] = 152
            with self.assertRaises(ValueError):
                latest_us_reports([first, changed])

    def test_sync_only_uses_the_projected_us_records(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            self.save_forecast(root)
            rows = export_public_us(root / "us-public-export", root, root / "outcomes")
            with patch("scripts.publish_reports.DATA_DIR", root), \
                    patch("scripts.publish_reports.export_public_us", return_value=rows), \
                    patch("scripts.publish_reports.publish", return_value={"new_revisions": 1}) as push:
                self.assertEqual(sync_us()["us_forecasts"], 1)
                self.assertEqual(push.call_args.kwargs["expected_us"],
                                 {DIRECTORY + "/" + public_us_filename(rows[0]): validate_public_us(rows[0])})

    def test_switch_sources_requires_same_reference_and_preserves_pending_identity(self):
        for before, after in ((PRICE_SOURCE, BACKUP_PRICE_SOURCE), (BACKUP_PRICE_SOURCE, PRICE_SOURCE)):
            with self.subTest(source=before), TemporaryDirectory() as folder:
                root = Path(folder)
                logs, outcomes, archive, site = (root / part for part in ("logs", "scores", "archive", "site"))
                target = self.save_forecast(logs, before)
                export_public_us(archive, logs, outcomes)
                data = {s: [{"date": "2026-11-25", "close": price}, {"date": target, "close": price+1}]
                        for s, price in (("NVDA", 150), ("AMD", 400), ("MSFT", 490))}
                options = dict(log_dir=logs, outcomes=outcomes, price_source=after)
                observed = target + "T16:30:00-05:00"
                data["AMD"][0]["close"] = 399.99
                settle_forecasts(data, observed, **options)
                self.assertFalse((outcomes / (target + ".json")).exists())
                data["AMD"][0]["close"] = 400
                settle_forecasts(data, observed, **options)
                report, = export_public_us(archive, logs, outcomes)
                self.assertEqual((report["reference_source"], report["score_source"]), (before, after))
                self.assertEqual(build_site(archive, site)["us_forecasts"][0]["status"], "scored")
                self.assertIn("Stock Analysis", (site / "us.html").read_text(encoding="utf-8"))
                for key in ("score_source", "reference_source"):
                    with self.assertRaises(ValueError):
                        validate_public_us({**report, key: "unknown"})

    def test_export_and_build_pending_and_scored_revisions(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            logs, outcomes, archive, site = (root / part for part in ("logs", "scores", "archive", "site"))
            target = self.save_forecast(logs)
            export_public_us(archive, logs, outcomes)
            initial = build_site(archive, site)
            self.assertEqual(initial["us_forecasts"][0]["status"], "pending")
            self.assertIn("待评分", (site / "us.html").read_text(encoding="utf-8"))
            histories = {s: [{"date": target, "close": price}]
                         for s, price in (("NVDA", 149), ("AMD", 399), ("MSFT", 491))}
            settle_forecasts(histories, target + "T13:30:00-05:00", log_dir=logs, outcomes=outcomes)
            export_public_us(archive, logs, outcomes)
            export_public_us(archive, logs, outcomes)
            final = build_site(archive, site)
            self.assertEqual(final["us_forecasts"], [{"date": target, "reference_date": "2026-11-25",
                                                      "status": "scored", "href": "us.html#day-" + target}])
            files = list((archive / DIRECTORY).glob("*.json"))
            self.assertEqual(len(files), 2)
            for path in files:
                self.assertNotIn("not-for-publication", path.read_text(encoding="utf-8"))
            html = (site / "us.html").read_text(encoding="utf-8")
            self.assertIn("模型命中 2/3", html)
            self.assertIn("基线命中 1/3", html)
            self.assertIn("$149.00", html)
            self.assertNotIn("not-for-publication", html)

    def test_rejects_non_whitelisted_data_and_wrong_filenames(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            self.save_forecast(root)
            report = export_public_us(root / "archive", root, root / "no-scores")[0]
            data = validate_public_us(report)
            with self.assertRaises(ValueError):
                validate_archive_file(f"{DIRECTORY}/2026-11-27.0000000000000000.json", data)
            report["rows"][0]["rationale"] = "not-for-publication"
            with self.assertRaises(ValueError):
                validate_public_us(report)
            self.assertTrue(json.loads(data)["rows"])


if __name__ == "__main__":
    unittest.main()
