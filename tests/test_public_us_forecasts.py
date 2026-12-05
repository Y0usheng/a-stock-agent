import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from agent.analysis import write_log
from agent.us_forecast import VERSION, forecast_path, settle_forecasts
from evals.experiments import canonical_hash
from evals.public_reports import build_site, validate_archive_file
from evals.public_us_forecasts import DIRECTORY, export_public_us, validate_public_us
from servers.us_research_sources import PRICE_SOURCE


class PublicUSForecastTests(unittest.TestCase):
    def save_forecast(self, logs):
        target = "2026-11-27"
        refs = {symbol: {"close": price, "baseline_direction": "up"}
                for symbol, price in (("NVDA", 150), ("AMD", 400), ("MSFT", 490))}
        frozen = {"protocol": VERSION, "target_session": target, "reference_session": "2026-11-25",
                  "information_cutoff_at": target + "T08:00:00-05:00",
                  "target_open_at": target + "T09:30:00-05:00",
                  "target_close_at": target + "T13:00:00-05:00", "horizon_days": 1, "references": refs}
        dataset = {"news_screen": {"forecast": frozen, "private_payload": "not-for-publication"},
                   "snapshot": [{"symbol": s, "close": r["close"]} for s, r in refs.items()]}
        report = {"us_forecast": {**frozen, "locked_at": target + "T08:05:00-05:00"}, "market": "us",
                  "execution_mode": "shadow", "execution": {"orders_submitted": 0},
                  "input_dataset": dataset, "dataset_fingerprint": canonical_hash(dataset), "data_sources": [PRICE_SOURCE],
                  "graph": {"status": "analysis_complete"}, "agent_sdk": {"budget": {"usage_complete": True}},
                  "predictions": [{"symbol": s, "direction": "down", "confidence": .6,
                                   "rationale": "not-for-publication"} for s in refs]}
        write_log(forecast_path(target, logs), report)
        return target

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
