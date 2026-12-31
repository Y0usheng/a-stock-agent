"""Validate the numeric public view, without opening a trading database or copying model text."""
from datetime import datetime
import json

from agent.us_allocation import POLICY, STATES, US, check_account, fill_price, review
from agent.us_focus import SYMBOLS
from agent.us_forecast import forecast_path, load_forecast
from config import LOG_DIR
from evals.experiments import canonical_hash


def _time(value):
    stamp = datetime.fromisoformat(value)
    if stamp.utcoffset() is None or stamp.isoformat() != value:
        raise ValueError("模拟盘时间戳无效")
    return stamp


def validate_paper(report):
    paper = report["paper"]
    plan, result = paper["plan"], paper["result"]
    fields = {"policy", "initial", "locked_at", "before", "targets", "orders"}
    if "calibrated" in plan and plan["calibrated"] is not None:
        fields.add("calibrated")
    if (set(paper) != {"plan", "result"} or set(plan) != fields
            or plan["policy"] != POLICY or plan["initial"] != US["initial_cash"] or report["horizon_days"] != 1
            or not _time(report["locked_at"]) <= _time(plan["locked_at"]) < _time(report["target_open_at"])):
        raise ValueError("公开模拟计划字段或冻结时间异常")
    before = plan["before"]
    orders = review(before, report["rows"], plan["targets"], plan.get("calibrated"))
    if canonical_hash(orders) != canonical_hash(plan["orders"]):
        raise ValueError("模拟股数与独立仓位检查不符")
    if result is None:
        return
    if (set(result) != {"settled_at", "states", "after"} or not report["score_observed_at"]
            or not _time(report["target_close_at"]) <= _time(report["score_observed_at"]) <= _time(result["settled_at"])
            or set(result["states"]) != set(SYMBOLS)):
        raise ValueError("美股结算来源或时间异常")
    after = result["after"]
    check_account(after)
    cash = before["cash"]
    for row in report["rows"]:
        s = row["symbol"]
        qty, state = orders[s]["qty"], result["states"][s]
        if state not in STATES or (state == "held") != (qty == 0):
            raise ValueError("美股成交状态异常")
        old, new = before["positions"][s], after["positions"][s]
        cost, shares = old["cost"], old["shares"]
        if state == "filled":
            price = fill_price(qty, row["target_close"])
            limit = row["reference_close"] * (1.02 if qty > 0 else .98)
            if (qty > 0 and price > limit) or (qty < 0 and price < limit):
                raise ValueError("模拟成交价超出事先限制")
            cash -= qty * price
            if qty > 0:
                cost = (shares * cost + qty * price) / (shares + qty)
            shares += qty
        if new["shares"] != shares or abs(new["cost"] - (cost if shares else 0)) > 1e-7:
            raise ValueError("模拟持仓变动和成交不符")
    # The underlying US account retains sub-cent precision between snapshots.
    if abs(cash - after["cash"]) > .010001:
        raise ValueError("模拟现金与成交不符")


def _read(path):
    if path.is_symlink():
        raise ValueError("美股组合记录路径无效")
    body = json.loads(path.read_text(encoding="utf-8"))
    if body.pop("fingerprint") != canonical_hash(body):
        raise ValueError("美股组合记录摘要不符")
    return body


def project_paper(report, folder, log_dir=LOG_DIR):
    day = report["target_session"]
    if folder.name != day or folder.is_symlink():
        raise ValueError("美股组合日期不符")
    saved = _read(folder / "plan.json")
    if saved["forecast"] != canonical_hash(load_forecast(forecast_path(day, log_dir), log_dir)):
        raise ValueError("美股组合与原始预测不匹配")
    paper = {"plan": saved["plan"], "result": None}
    path = folder / "settlement.json"
    if path.exists():
        settled = _read(path)
        if settled["plan_id"] != canonical_hash(saved["plan"]) or settled["score_id"] != canonical_hash(report):
            raise ValueError("美股结算与原始计划或真实评分不匹配")
        paper["result"] = settled["result"]
    validate_paper({**report, "paper": paper})
    return paper
