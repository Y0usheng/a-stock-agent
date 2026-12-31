import importlib.util
import json
import os
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from agent import us_paper as runner
from agent.us_allocation import POLICY, US, execution_status, review
from agent.us_focus import SYMBOLS
from agent.us_forecast import forecast_path, forecast_window, settle_forecasts, load_forecast
from evals.experiments import canonical_hash
from evals.public_reports import build_site
from evals.public_us_forecasts import (export_public_us, project_forecast, latest_us_reports, validate_public_us)
from evals.public_us_paper import validate_paper
import test_public_us_forecasts as fixtures


def load_account(path):
    with patch.dict(os.environ, ASTOCK_MARKET="us"):
        spec = importlib.util.spec_from_file_location("paper_test_us", Path(__file__).parents[1] / "servers/account_server.py")
        account = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(account)
        account.DB_PATH = path
        return account


class PortfolioTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.account = load_account(self.root / "sim.db")
        self.logs, self.outcomes = self.root / "logs", self.root / "scores"
        fixture = fixtures.PublicUSForecastTests()
        self.day = fixture.save_forecast(self.logs)
        fixture.add_research(self.logs, self.day)
        self.path = forecast_path(self.day, self.logs)
        self.folder = self.root / "us_paper" / self.day
        self.report = project_forecast(self.path, self.logs, self.outcomes)
        self.before = runner.snapshot(self.account)
        self.targets = {s: {"target": 12, "reason": "probe"} for s in SYMBOLS}
        self.plan = {"policy": POLICY, "initial": US["initial_cash"], "before": self.before,
                     "locked_at": self.day + "T09:02:00-05:00", "targets": self.targets,
                     "orders": review(self.before, self.report["rows"], self.targets)}
        self.when = datetime.fromisoformat(self.day + "T13:31:00-05:00")

    def score(self):
        histories = {s: [{"date": self.day, "close": price, "low": price - 1, "high": price + 1, "volume": vol}]
                     for s, price, vol in (("NVDA", 151, 90000), ("AMD", 420, 90000), ("MSFT", 490, 100))}
        settle_forecasts(histories, self.when.isoformat(), log_dir=self.logs, outcomes=self.outcomes)
        self.report = project_forecast(self.path, self.logs, self.outcomes)
        return {s: hist[0] for s, hist in histories.items()}

    def test_settlement_recovery_and_public_report(self):
        runner.save(self.folder / "plan.json", {"forecast": canonical_hash(load_forecast(self.path, self.logs)),
                                               "plan": self.plan, "theses": {"private": "do-not-publish"}})
        archive = self.root / "archive"
        pending, = export_public_us(archive, self.logs, self.outcomes)
        self.assertIsNone(pending["paper"]["result"])
        self.assertEqual(self.plan["orders"]["NVDA"], {"qty": 30, "limited": True})
        self.assertEqual(self.account.get_trades(), [])
        bars = self.score()
        with patch.object(runner, "now", return_value=self.when):
            # Crash after the account commit but before its receipt reaches disk.
            with patch.object(runner, "save", side_effect=OSError("interrupted")), self.assertRaises(OSError):
                runner.settle(self.account, self.folder, self.report, self.plan, bars)
            runner.settle(self.account, self.folder, self.report, self.plan, bars)
        self.assertEqual(len(self.account.get_trades()), 1)
        settled, = export_public_us(archive, self.logs, self.outcomes)
        outcome = settled["paper"]["result"]
        self.assertEqual(outcome["states"], {"NVDA": "filled", "AMD": "deviation", "MSFT": "liquidity"})
        self.assertAlmostEqual(outcome["after"]["cash"], round(150000 - 30 * 151.0453, 2))
        self.assertEqual(latest_us_reports([settled, pending]), [settled])
        site = self.root / "site"
        build_site(archive, site)
        page = (site / "index.html").read_text(encoding="utf-8")
        self.assertIn("现持 30 股", page)
        self.assertIn("已结算 · 1 笔成交", page)
        self.assertNotIn("do-not-publish", page)
        self.assertNotIn("theses", json.dumps(settled))
        for change in (dict(notes="not allowed"), dict(cash=150000)):
            wrong = deepcopy(settled)
            wrong["paper"]["result"]["after"].update(change)
            with self.assertRaises(ValueError):
                validate_public_us(wrong)
        wrong = deepcopy(settled)
        wrong["paper"]["plan"]["targets"]["NVDA"]["reason"] = "trend"
        with self.assertRaises(ValueError):
            latest_us_reports([wrong, pending])

    def test_sell_and_deviation(self):
        self.account.authorize_run("prior", "2026-11-25", ["NVDA"])
        self.assertTrue(self.account.buy("NVDA", "NVDA", 10, 149, "test", "prior", "prior-NVDA",
                                         "2026-11-25", 50000)["ok"])
        self.plan["before"] = runner.snapshot(self.account)
        self.targets["NVDA"].update(target=0, reason="exit")
        self.plan["orders"] = review(self.plan["before"], self.report["rows"], self.targets)
        bars = self.score()
        self.assertEqual(execution_status(-10, 150, {**bars["NVDA"], "close": 147, "low": 146}), "deviation")
        with patch.object(runner, "now", return_value=self.when):
            runner.settle(self.account, self.folder, self.report, self.plan, bars)
        self.assertFalse(self.account.get_account()["positions"])
        self.assertGreater(self.account.get_account()["cash"], 150000)

    def test_no_late_planning_or_early_fills(self):
        stamp = datetime.fromisoformat(self.plan["locked_at"])
        window, _ = forecast_window(stamp)
        runner.verify_window(self.report, window, stamp)
        for at in (self.when, datetime.fromisoformat(self.day + "T09:30:00-05:00")):
            with self.assertRaises(ValueError):
                runner.verify_window(self.report, window, at)
        with self.assertRaises(ValueError):
            runner.verify_window({**self.report, "horizon_days": 2}, window, stamp)
        bars = self.score()
        with patch.object(runner, "now", return_value=stamp), self.assertRaises(ValueError):
            runner.settle(self.account, self.folder, self.report, self.plan, bars)
        bars["MSFT"]["close"] = 123
        with patch.object(runner, "now", return_value=self.when), self.assertRaises(ValueError):
            runner.settle(self.account, self.folder, self.report, self.plan, bars)
        self.assertFalse(self.account.get_trades())

    def test_risk_caps_no_leverage_and_tampering(self):
        for row in self.report["rows"]:
            row["prediction"] = "up"
        self.assertEqual(review(self.before, self.report["rows"], self.targets)["NVDA"]["qty"], 50)
        self.before["cash"] = 1
        self.assertFalse(any(r["qty"] for r in review(self.before, self.report["rows"], self.targets).values()))
        self.targets["MSFT"]["target"] = -2
        with self.assertRaises(ValueError):
            review(self.before, self.report["rows"], self.targets)
        self.plan["locked_at"] = self.report["target_open_at"]
        with self.assertRaises(ValueError):
            validate_paper({**self.report, "paper": {"plan": self.plan, "result": None}})

    def test_spent_budget_cannot_be_reused(self):
        sdk = {"model_access": "subscription", "budget": {"usage_complete": True, "rejected_calls": 0,
               "requests_started": 3, "request_limit": 4, "token_limit": 40000, "total_tokens": 30000,
               "request_timeout": 120, "input_char_limit": 24000},
               "role_models": {"investment-manager": {"model": runner.DEFAULT_OPENAI_MODEL}},
               "role_usage": [{"role": role, "input_tokens": 9000, "output_tokens": 1000,
                               "cached_input_tokens": 0, "reasoning_output_tokens": 0}
                              for role in ("fundamental-analyst", "investment-manager", "risk-manager")]}
        self.assertEqual(runner.remaining_client(sdk).requests_started, 3)
        for change in (dict(usage_complete=False), dict(request_limit=3), dict(token_limit=36000)):
            with self.assertRaises(ValueError):
                runner.remaining_client({**sdk, "budget": {**sdk["budget"], **change}})
