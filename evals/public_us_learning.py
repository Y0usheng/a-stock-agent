"""Only allow bounded counts, dates, direction enums and performance measurements."""
from datetime import date
from math import isfinite

from agent.us_focus import SYMBOLS

STATUS = {"awaiting_proposal": "等待经理提案", "testing": "新样本对照中", "rejected": "候选未通过",
          "activated": "新版本通过验证", "rolled_back": "已回滚", "insufficient_data": "训练样本不足"}


def _count(x):
    return type(x) is int and 0 <= x <= 10**7


def _number(x):
    return type(x) in (float, int) and isfinite(x) and -100 <= x <= 10**7


def _day(value):
    return date.fromisoformat(value).isoformat() == value


def validate_learning(report, timestamp):
    item = report["learning"]
    paper = report["paper"]
    earliest = paper["result"]["settled_at"] if paper["result"] else paper["plan"]["locked_at"]
    if (set(item) != {"as_of", "stocks", "opportunities", "benchmark", "strategy"}
            or timestamp(item["as_of"]) < timestamp(earliest)
            or set(item["stocks"]) not in (set(), set(SYMBOLS))
            or set(item["opportunities"]) != set(SYMBOLS)):
        raise ValueError("美股学习字段或时间无效")
    for stock in item["stocks"].values():
        if (set(stock) != {"n", "hits", "up", "up_hits", "last_error"}
                or not all(_count(stock[k]) for k in ("n", "hits", "up", "up_hits"))
                or not stock["up_hits"] <= stock["up"] <= stock["n"]
                or not stock["up_hits"] <= stock["hits"] <= stock["n"]):
            raise ValueError("个股样本计数异常")
        error = stock["last_error"]
        if error is not None and (not isinstance(error, list) or len(error) != 3 or not _day(error[0])
                or error[0] > report["target_session"] or error[1] == error[2]
                or not set(error[1:]) <= {"up", "down", "flat"}):
            raise ValueError("个股错误记录异常")
    for horizons in item["opportunities"].values():
        if set(horizons) != {"5", "20", "60"}:
            raise ValueError("观望评估期无效")
        for h in horizons.values():
            if (set(h) != {"pending", "blocked", "n", "wins", "mean"}
                    or not all(_count(h[k]) for k in ("pending", "blocked", "n", "wins"))
                    or h["wins"] > h["n"] or (not _number(h["mean"]) if h["n"] else h["mean"] is not None)):
                raise ValueError("观望统计无效")
    b = item["benchmark"]
    if b is not None and (set(b) != {"start", "end", "account", "cash", "equal", "QQQ", "SPY"}
            or not _day(b["start"]) or not _day(b["end"]) or not b["start"] <= b["end"] <= report["target_session"]
            or not all(_number(b[k]) for k in ("account", "cash", "equal")) or b["cash"] != 0
            or not all(b[k] is None or _number(b[k]) for k in ("SPY", "QQQ"))):
        raise ValueError("美股基准字段无效")
    s = item["strategy"]
    if (set(s) != {"status", "train", "test", "candidate", "baseline", "active"} or s["status"] not in STATUS
            or type(s["active"]) is not bool or not _count(s["train"]) or not _count(s["test"])
            or not all(s[k] is None or (_number(s[k]) and 0 <= s[k] <= 1) for k in ("candidate", "baseline"))):
        raise ValueError("策略验证字段无效")
