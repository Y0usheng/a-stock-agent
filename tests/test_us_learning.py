from copy import deepcopy
from datetime import date, timedelta
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from agent.us_allocation import review, US
from agent.us_focus import SYMBOLS
from agent.us_forecast import stock_memory
from agent.us_learning import remember, public_snapshot
from agent.us_paper import schema, manager_input
from agent.us_performance import benchmark, counterfactual, record_bars, etf_prices
from agent.us_policy import evaluate, effective_confidence, store_record
from evals.public_us_learning import validate_learning
from evals.public_us_forecasts import _timestamp
from servers.us_research_sources import PRICE_SOURCE, parse_stock_analysis_bars


def labels(n, correct=True, start=0):
    result = []
    for i in range(start, start+n):
        day = (date(2026, 1, 1) + timedelta(days=i)).isoformat()
        result.append({"target_session": day, "locked_at": day + "T08:00:00-05:00",
                       "observed_at": day + "T17:00:00-05:00",
                       "rows": [{"symbol": s, "predicted": "up", "actual": "up" if correct else "down",
                                 "confidence": .51, "correct": correct} for s in SYMBOLS]})
    return result


def portfolio(day="2026-12-31", price=100., cash=150000.):
    before = {"cash": US["initial_cash"], "positions": {s: {"shares": 0, "cost": 0} for s in SYMBOLS}}
    rows = [{"symbol": s, "reference_close": 100., "target_close": price, "confidence": .51,
             "prediction": "up"} for s in SYMBOLS]
    targets = {s: {"target": 0, "reason": "mixed"} for s in SYMBOLS}
    plan = {"locked_at": day + "T08:00:00-05:00", "before": before, "targets": targets,
            "orders": review(before, rows, targets)}
    bars = {s: {"low": price-1, "high": price+1, "close": price, "volume": 100000} for s in SYMBOLS}
    return {"target_session": day, "rows": rows, "bars": bars,
            "paper": {"plan": plan, "result": {"after": {**before, "cash": cash},
                                              "settled_at": day + "T17:00:00-05:00"}}}


class LearningTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.home = Path(folder.name)
        self.proposed = "2026-01-10T20:00:00-05:00"
        self.asof = "2026-01-14T20:00:00-05:00"

    def test_memory_does_not_pool_names(self):
        data = labels(2)
        data[0]["rows"][1].update(actual="down", correct=False)
        by_stock = stock_memory(data)
        self.assertEqual(by_stock["AMD"]["hits"], 1)
        self.assertEqual(by_stock["AMD"]["last_error"], ["2026-01-01", "up", "down"])
        self.assertEqual(by_stock["MSFT"]["hits"], 2)
        self.assertIsNone(by_stock["MSFT"]["last_error"])
        self.assertEqual(set(schema()["required"]), {*SYMBOLS, "trial"})

    def test_no_leakage_no_reuse_and_activation(self):
        data = labels(14)
        small, active = evaluate(self.home, data, "2026-01-09T20:00:00-05:00", "calibrate_5")
        self.assertEqual(small["status"], "insufficient_data")
        self.assertIsNone(active)
        start, _ = evaluate(self.home, data, self.proposed, "calibrate_5")
        self.assertEqual((start["train"], start["test"]), (30, 0))
        partial, active = evaluate(self.home, data, "2026-01-14T16:00:00-05:00", "calibrate_10")
        self.assertEqual(partial["test"], 9)
        self.assertIsNone(active)
        info, active = evaluate(self.home, data, self.asof)
        self.assertEqual((info["status"], info["test"]), ("activated", 12))
        self.assertEqual(active["parameters"]["calibrator"]["bins"], 5)
        self.assertEqual(effective_confidence(active, data[0]["rows"])["NVDA"], 1.)
        new, _ = evaluate(self.home, data, self.asof, "calibrate_10")
        self.assertEqual(new["test"], 0)
        with self.assertRaises(ValueError):
            evaluate(self.home, data, self.proposed)

    def test_rollback_for_performance_and_corruption(self):
        for problem in ("modified", "underperformance"):
            root = self.home / problem
            data = labels(14)
            evaluate(root, data, self.proposed, "calibrate_5")
            _, active = evaluate(root, data, self.asof)
            if problem == "modified":
                (root / "strategy" / "versions" / (active["id"] + ".py")).write_text("invalid")
            else:
                data += labels(4, False, 14)
            report, active = evaluate(root, data, "2026-01-18T20:00:00-05:00")
            self.assertEqual(report["status"], "rolled_back")
            self.assertIsNone(active)

    def test_poor_trial_rejected_and_training_tamper_stops(self):
        data = labels(10) + labels(4, False, 10)
        evaluate(self.home, data, self.proposed, "calibrate_5")
        altered = deepcopy(data)
        altered[0]["rows"][0]["confidence"] = 1
        with self.assertRaises(ValueError):
            evaluate(self.home, altered, self.asof)
        report, active = evaluate(self.home, data, self.asof)
        self.assertEqual(report["status"], "rejected")
        self.assertIsNone(active)

    def test_calibration_cannot_relax_risk(self):
        p = portfolio()
        plan = p["paper"]["plan"]
        plan["targets"]["AMD"]["target"] = 20
        args = [plan["before"], p["rows"], plan["targets"]]
        self.assertEqual(review(*args), review(*args, dict.fromkeys(SYMBOLS, .99)))
        for r in p["rows"]:
            r["confidence"] = .9
        self.assertLess(review(*args, dict.fromkeys(SYMBOLS, .35))["AMD"]["qty"], review(*args)["AMD"]["qty"])

    def test_past_only_exchange_calendar_and_counterfactual_isolation(self):
        p = portfolio()
        base = deepcopy(p)
        cutoff = "2027-01-08T16:15:00-05:00"
        root = self.home / "paper"
        (root / "2026-12-31").mkdir(parents=True)
        (root / "2026-12-31" / "plan.json").touch()
        histories = {s: [{"date": "2027-01-08", **bar} ] for s, bar in portfolio(price=110.)["bars"].items()}
        record_bars(histories, PRICE_SOURCE, "2027-01-08T12:00:00-05:00", home=self.home, paper_root=root)
        self.assertFalse((self.home / "prices/2027-01-08.json").exists())
        record_bars(histories, PRICE_SOURCE, cutoff, home=self.home, paper_root=root)
        _, early = counterfactual([p], "2027-01-08T16:05:00-05:00", home=self.home)
        self.assertEqual(early["AMD"]["5"]["n"], 0)
        samples, stats = counterfactual([p], cutoff, home=self.home)
        self.assertEqual([s["target"] for s in samples[:3]], ["2027-01-08", "2027-02-01", "2027-03-31"])
        self.assertEqual(stats["MSFT"]["5"]["wins"], 1)
        self.assertLess(stats["MSFT"]["5"]["mean"], 10.)
        self.assertEqual(stats["MSFT"]["20"]["pending"], 1)
        self.assertEqual(p, base)
        p["paper"]["plan"]["targets"]["MSFT"]["target"] = 3
        p["bars"]["AMD"].update(close=105., high=106.)
        samples, stats = counterfactual([p], cutoff, home=self.home)
        self.assertEqual(len(samples), 6)
        self.assertEqual(stats["AMD"]["5"]["blocked"], 1)
        self.assertEqual(stats["AMD"]["5"]["n"], 0)

    def test_control_same_start_no_fake_prices(self):
        papers = [portfolio(), portfolio("2027-01-08", 104, 151500)]
        self.assertIsNone(benchmark([], self.home))
        b = benchmark(papers, self.home)
        self.assertIsNone(b["QQQ"])
        self.assertEqual((b["equal"], b["account"], b["cash"]), (4., 1., 0))
        for p, cost in zip(papers, (200, 190)):
            day = p["target_session"]
            store_record(self.home / "etf" / (day + ".json"), {"day": day, "source": PRICE_SOURCE,
                                                             "prices": {"QQQ": cost, "SPY": 100}})
        b = benchmark(papers, self.home)
        self.assertEqual((b["QQQ"], b["SPY"]), (-5., 0.))

    def test_public_summary_contains_no_unchecked_fields(self):
        p = portfolio()
        cutoff = "2027-01-08T16:15:00-05:00"
        samples, stats = counterfactual([p], cutoff, home=self.home)
        info, _ = evaluate(self.home, labels(10), cutoff)
        summary = {"as_of": cutoff, "stocks": stock_memory(labels(10)), "opportunities": stats,
                   "benchmark": benchmark([p], self.home), "strategy": info}
        remember(self.home, p, summary, samples, None)
        p["learning"] = public_snapshot(self.home, p)
        validate_learning(p, _timestamp)
        self.assertNotIn("samples", p["learning"])
        p["learning"]["stocks"]["AMD"]["private"] = "text"
        with self.assertRaises(ValueError):
            validate_learning(p, _timestamp)

    def test_etf_parser_ignores_intraday_validates_exchange(self):
        dates = [(date(2026, 12, 31)-timedelta(days=i)).isoformat() for i in range(65)]
        values = [dates, [100]*65, [120]*65, [90]*65, [110]*65, [50000]*65]
        html = ('<link rel="canonical" href="https://stockanalysis.com/etf/spy/history/"/>'
                '<div>NYSEARCA: SPY · Real-Time Price · USD</div>'
                'cols:["t","o","h","l","c","v"],v:' + json.dumps(values)).encode()
        self.assertEqual(parse_stock_analysis_bars(html, "SPY", dates[1])[-1]["date"], dates[1])
        with self.assertRaises(ValueError):
            parse_stock_analysis_bars(html, "QQQ", dates[1])


class ETFTests(unittest.IsolatedAsyncioTestCase):
    async def test_latest_learning_reaches_manager_and_whitelisted_page(self):
        from agent.us_learning import review_portfolio
        from evals.us_daily_page import _learning
        papers = [portfolio(), portfolio("2027-01-08", 101.)]
        data = labels(10)
        doc = {"us_forecast": {"target_session": "2027-01-11"},
               "input_dataset": {"news_screen": {"forecast_feedback": {"sample_count": 30}},
                                 "snapshot": [{"symbol": s, "close": 101., "ma5": 102, "ma20": 103,
                                               "ma60": 104, "change_pct": 1, "rsi14": 40} for s in SYMBOLS]},
               "predictions": [{"symbol": s, "confidence": .5, "direction": "up", "rationale": "test"}
                               for s in SYMBOLS], "decisions": [{"symbol": s, "reason": "test"} for s in SYMBOLS]}
        with TemporaryDirectory() as tmp, patch("agent.us_learning.collect", return_value=(data, papers)), \
                patch("agent.us_learning.now", return_value="2027-01-08T17:20:00-05:00"):
            summary, _ = await review_portfolio("calibrate_5", home=Path(tmp), refresh=False)
            pending = public_snapshot(Path(tmp), papers[-1])
            self.assertEqual(summary, pending)
            before = papers[-1]["paper"]["result"]["after"]
            prompt = manager_input(doc, before, [], summary, dict.fromkeys(SYMBOLS, .42))
            payload = json.loads(prompt[prompt.index('{"codes"'):])
            self.assertEqual(payload["facts"][0]["confidence"], .42)
            self.assertEqual(payload["facts"][0]["raw_confidence"], .5)
            self.assertEqual(payload["review"]["flat_trials"]["AMD"]["5"][:2], [1, 1])
            self.assertEqual(payload["review"]["benchmark"]["equal"], 1.)
            self.assertEqual(payload["review"]["stocks"]["MSFT"]["hits"], 10)
            rendered = _learning({**papers[-1], "learning": pending})
            self.assertIn("经理复盘", rendered)
            self.assertIn("新样本对照中", rendered)
            self.assertIn("QQQ 待核验", rendered)

    async def test_failed_benchmark_does_not_invent_a_return(self):
        with TemporaryDirectory() as tmp, patch("agent.us_performance.nasdaq_bars", side_effect=ValueError), \
                patch("agent.us_performance.stock_analysis_bars", side_effect=ValueError):
            await etf_prices(["2026-12-31"], Path(tmp))
            self.assertIsNone(benchmark([portfolio()], Path(tmp))["SPY"])
