"""Review verified US paper decisions. This module never opens the account or starts a model."""
import asyncio
from datetime import datetime

from agent.operations import market_lock
from agent.us_forecast import OUTCOMES, forecast_path, load_forecast, stock_memory
from agent.us_performance import HOME, benchmark, counterfactual, etf_prices
from agent.us_policy import evaluate, read_record, stamp, store_record
from config import DATA_DIR, DEFAULT_OPENAI_MODEL, LOG_DIR
from evals.experiments import canonical_hash
from evals.public_us_forecasts import project_forecast, validate_public_us
from evals.public_us_paper import project_paper
from servers.data_quality import market_zone


def now():
    return datetime.now(market_zone("us")).isoformat()


def collect(cutoff, *, logs=LOG_DIR, outcomes=OUTCOMES, paper_root=DATA_DIR / "us_paper"):
    """Validate the same immutable identities used in publication before feeding anything back."""
    batches, papers = [], []
    for path in sorted((logs / "shadow").glob("*.us-forecast-v2.us.json")):
        doc = load_forecast(path, logs)
        r = project_forecast(path, logs, outcomes)
        validate_public_us(r)
        day = r["target_session"]
        if stamp(r["locked_at"]) > stamp(cutoff):
            continue
        observed = r["score_observed_at"]
        score = None
        if observed and stamp(observed) <= stamp(cutoff):
            score = read_record(outcomes / (day + ".json"))
            if score["forecast_fingerprint"] != canonical_hash(doc):
                raise ValueError("美股学习评分与冻结预测不符")
            sdk = doc["agent_sdk"]
            if (r["horizon_days"] == 1 and sdk.get("model_access") == "subscription"
                    and sdk["role_models"]["investment-manager"]["model"] == DEFAULT_OPENAI_MODEL):
                batches.append({k: score[k] for k in ("target_session", "observed_at", "locked_at", "rows")})
        folder = paper_root / day
        if not (folder / "plan.json").exists():
            continue
        paper = project_paper(r, folder, logs)
        if stamp(paper["plan"]["locked_at"]) > stamp(cutoff):
            continue
        if paper["result"] and stamp(paper["result"]["settled_at"]) > stamp(cutoff):
            paper["result"] = None
        if paper["result"] and (not score or any(score["bars"][i["symbol"]]["close"] != i["target_close"]
                                                for i in r["rows"])):
            raise ValueError("美股复盘结算与真实收盘不一致")
        if papers and (not papers[-1]["paper"]["result"]
                       or papers[-1]["paper"]["result"]["after"] != paper["plan"]["before"]):
            raise ValueError("美股复盘账户记录不连续")
        papers.append({**r, "paper": paper, "bars": score["bars"] if paper["result"] else None})
    if any(not forecast_path(p.parent.name, logs).is_file() for p in paper_root.glob("*/plan.json")):
        raise ValueError("有模拟计划无法匹配本轮可见的冻结预测，请核对研究记录和时间")
    return batches, papers


def _phase(r):
    return "settled" if r["paper"]["result"] else "planned"


def _state_path(home, report):
    return home / "reviews" / (report["target_session"] + "." + _phase(report) + ".json")


def public_snapshot(home, report):
    path = _state_path(home, report)
    if not path.exists():
        return None
    saved = read_record(path)
    if saved["paper_hash"] != canonical_hash(report["paper"]):
        raise ValueError("学习记录与模拟计划不一致")
    return saved["summary"]


def remember(home, report, summary, samples, active):
    path = _state_path(home, report)
    state = {"paper_hash": canonical_hash(report["paper"]), "summary": summary,
             "samples": samples, "active_id": active["id"] if active else None}
    if not path.exists():
        store_record(path, state)
    store_record(home / "latest.json", state)


async def review_portfolio(proposal="keep", *, home=HOME, refresh=True):
    batches, papers = collect(now())
    settled = [r for r in papers if r["paper"]["result"]]
    if refresh and settled:
        try:
            await asyncio.wait_for(etf_prices(sorted({settled[0]["target_session"], settled[-1]["target_session"]}),
                                              home), timeout=35)
        except asyncio.TimeoutError:
            print("ETF 基准暂不可用，继续账户复盘。")
    cutoff = now()
    samples, opportunities = counterfactual(papers, cutoff, home=home)
    family = home / "policies" / canonical_hash(["us", DEFAULT_OPENAI_MODEL, 1])[:16]
    strategy, active = evaluate(family, batches, cutoff, proposal)
    summary = {"as_of": cutoff, "stocks": stock_memory(batches), "opportunities": opportunities,
               "benchmark": benchmark(settled, home), "strategy": strategy}
    if papers:
        remember(home, papers[-1], summary, samples, active)
    print("美股学习", len(batches) * 3, "条单日评分，已到期观望结果",
          sum(x["state"] == "mature" for x in samples), "策略", strategy["status"])
    return summary, active


if __name__ == "__main__":
    with market_lock("us", DATA_DIR / "run_locks"):
        asyncio.run(review_portfolio())
