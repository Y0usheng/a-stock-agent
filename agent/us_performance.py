"""Non-tradable controls and independent one-percent counterfactuals. No account writes."""
import asyncio
from datetime import date, timedelta
from functools import lru_cache
from math import floor, isfinite

import requests

from agent.us_allocation import US, execution_status, fill_price, total
from agent.us_focus import SYMBOLS
from agent.us_policy import read_record, stamp, store_record
from config import DATA_DIR
from servers.us_research_sources import (BENCHMARKS, PRICE_SOURCE, BACKUP_PRICE_SOURCE, PRICE_SOURCES,
                                         nasdaq_bars, stock_analysis_bars)

HOME = DATA_DIR / "us_learning"
HORIZONS = (5, 20, 60)


@lru_cache(maxsize=32)
def calendar(first, last):
    import pandas_market_calendars as calendars
    schedule = calendars.get_calendar("NASDAQ").schedule(start_date=first, end_date=last)
    return {d.date().isoformat(): row["market_close"].to_pydatetime() for d, row in schedule.iterrows()}


def record_bars(histories, source, observed, *, home=HOME, paper_root=DATA_DIR / "us_paper"):
    # Preserve exact exit bars on non-research days too, including days the computer was off.
    plans = sorted(paper_root.glob("*/plan.json"))
    if not plans:
        return
    first = plans[0].parent.name
    today = stamp(observed).date().isoformat()
    if first > today or source not in PRICE_SOURCES:
        return
    schedule = calendar(max(first, (stamp(observed).date() - timedelta(days=230)).isoformat()), today)
    indexed = {s: {r["date"]: r for r in histories[s]} for s in SYMBOLS}
    for day, close in schedule.items():
        path = home / "prices" / (day + ".json")
        if close > stamp(observed) or path.exists() or any(day not in indexed[s] for s in SYMBOLS):
            continue
        bars = {s: {k: indexed[s][day][k] for k in ("low", "high", "close", "volume")} for s in SYMBOLS}
        store_record(path, {"day": day, "observed": observed, "source": source, "bars": bars})


async def etf_prices(days, home=HOME):
    """Fail independently of the trading path. Both ETFs must belong to the same series."""
    missing = [d for d in days if not (home / "etf" / (d + ".json")).exists()]
    if not missing:
        return
    for source, fetch in ((PRICE_SOURCE, nasdaq_bars), (BACKUP_PRICE_SOURCE, stock_analysis_bars)):
        try:
            rows = await asyncio.gather(*(asyncio.to_thread(fetch, s, max(days), require_session=False)
                                          for s in BENCHMARKS))
            indexed = {s: {r["date"]: r["close"] for r in bars} for s, bars in zip(BENCHMARKS, rows)}
            for day in list(missing):
                if all(day in indexed[s] for s in BENCHMARKS):
                    store_record(home / "etf" / (day + ".json"), {"day": day, "source": source,
                                 "prices": {s: indexed[s][day] for s in BENCHMARKS}})
                    missing.remove(day)
            if not missing:
                return
        except (requests.RequestException, KeyError, ValueError, TypeError, OverflowError, AttributeError):
            continue
    print("ETF 基准缺少对应收盘，保留待核验，不影响组合决策。")


def _prices(report):
    return {r["symbol"]: r["target_close"] for r in report["rows"]}


def _pct(end, start):
    return round((end / start - 1) * 100, 5)


def benchmark(settled, home=HOME):
    if not settled:
        return None
    first, last = settled[0], settled[-1]
    start, end = first["target_session"], last["target_session"]
    a, b = _prices(first), _prices(last)
    base = sum(b[s] / a[s] for s in SYMBOLS) / len(SYMBOLS)
    equity = total(last["paper"]["result"]["after"], b)
    result = {"start": start, "end": end, "account": _pct(equity, US["initial_cash"]),
              "equal": _pct(base, 1), "cash": 0, "QQQ": None, "SPY": None}
    paths = [home / "etf" / (d + ".json") for d in (start, end)]
    if all(p.exists() for p in paths):
        records = [read_record(p) for p in paths]
        for day, record in zip((start, end), records):
            if (record["day"] != day or record["source"] not in PRICE_SOURCES
                    or set(record["prices"]) != set(BENCHMARKS)
                    or not all(type(v) in (int, float) and isfinite(v) and v > 0 for v in record["prices"].values())):
                raise ValueError("ETF 行情记录无效")
        for s in BENCHMARKS:
            result[s] = _pct(records[1]["prices"][s], records[0]["prices"][s])
    return result


def counterfactual(papers, cutoff, *, home=HOME):
    """For each genuine flat decision, buy at the planned close and mark a hypothetical exit.
    Each experiment is independent and never becomes a real or simulated account order.
    """
    if not papers:
        return [], {}
    schedule = calendar(papers[0]["target_session"],
                        (date.fromisoformat(papers[-1]["target_session"]) + timedelta(days=120)).isoformat())
    days = list(schedule)
    samples = []
    prices = {p["target_session"]: p["bars"] for p in papers if p["paper"]["result"]
              and stamp(p["paper"]["result"]["settled_at"]) <= stamp(cutoff)}
    stats = {s: {str(h): {"pending": 0, "blocked": 0, "n": 0, "wins": 0, "mean": None}
                 for h in HORIZONS} for s in SYMBOLS}
    for report in papers:
        day = report["target_session"]
        plan = report["paper"]["plan"]
        if stamp(plan["locked_at"]) > stamp(cutoff):
            continue
        for row in report["rows"]:
            s = row["symbol"]
            if (plan["before"]["positions"][s]["shares"] or plan["orders"][s]["qty"]
                    or plan["targets"][s]["target"] > 0):
                continue
            ref = row["reference_close"]
            qty = floor(plan["before"]["cash"] * .01 / (ref * 1.02))
            status = "pending"
            if not qty:
                status = "blocked"
            elif day in prices:
                status = execution_status(qty, ref, prices[day][s])
            for h in HORIZONS:
                target = days[days.index(day) + h]
                sample = {"symbol": s, "day": day, "target": target, "horizon": h, "shares": qty,
                          "reason": plan["targets"][s]["reason"], "state": "pending"}
                metric = stats[s][str(h)]
                if status not in ("pending", "filled"):
                    sample.update(state="blocked", cause=status)
                elif status == "filled" and schedule[target] <= stamp(cutoff):
                    path = home / "prices" / (target + ".json")
                    if target not in prices and path.exists():
                        saved = read_record(path)
                        if saved["day"] != target or saved["source"] not in PRICE_SOURCES:
                            raise ValueError("机会成本行情身份异常")
                        if schedule[target] <= stamp(saved["observed"]) <= stamp(cutoff):
                            prices[target] = saved["bars"]
                    if target in prices:
                        bar = prices[target][s]
                        entry = fill_price(qty, prices[day][s]["close"])
                        # No pre-set sell limit on a time-based hypothetical exit.
                        exit_state = execution_status(-qty, bar["close"], bar)
                        if exit_state != "filled":
                            sample.update(state="blocked", cause=exit_state)
                        else:
                            exit_px = fill_price(-qty, bar["close"])
                            change = _pct(exit_px, entry)
                            sample.update(state="mature", entry=entry, exit=exit_px,
                                          return_pct=change, pnl=round(qty * (exit_px - entry), 2))
                            metric["n"] += 1
                            metric["wins"] += int(change > 0)
                            metric["sum"] = metric.get("sum", 0) + change
                if sample["state"] != "mature":
                    metric[sample["state"]] += 1
                samples.append(sample)
    for horizons in stats.values():
        for metric in horizons.values():
            if metric["n"]:
                metric["mean"] = round(metric.pop("sum") / metric["n"], 5)
    return samples, stats
