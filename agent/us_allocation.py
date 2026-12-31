"""US paper portfolio v1. The AI proposes weights, the host alone derives share counts."""
from math import floor, isfinite

from agent.us_focus import SYMBOLS
from config import MARKETS, MAX_POSITION_PCT

US = MARKETS["us"]
REASONS = {
    "trend": "中期趋势支持", "probe": "小仓试探，等待验证", "recovery": "回升信号",
    "thesis": "公司研究支持", "hold": "原有逻辑仍成立", "mixed": "信号分歧",
    "evidence": "公司证据不足", "weak": "价格走弱", "risk": "控制风险敞口",
    "exit": "原有逻辑失效", "rebalance": "调整配置比例",
}
STATES = {
    "held": "维持原仓", "filled": "已成交", "deviation": "超出限价，未成交",
    "liquidity": "成交量不足", "range": "全天单一价格", "limit": "触发账户限制",
}
POLICY = "us-long-paper-v1"


def total(account, prices):
    return round(account["cash"] + sum(account["positions"][s]["shares"] * prices[s] for s in SYMBOLS), 2)


def check_account(account):
    if (set(account) != {"cash", "positions"} or set(account["positions"]) != set(SYMBOLS)
            or type(account["cash"]) not in (int, float) or not 0 <= account["cash"] < 1e12):
        raise ValueError("模拟账户字段无效")
    for p in account["positions"].values():
        if (set(p) != {"shares", "cost"} or type(p["shares"]) is not int or not 0 <= p["shares"] < 10**9
                or type(p["cost"]) not in (int, float) or not 0 <= p["cost"] < 1e9
                or bool(p["shares"]) != bool(p["cost"])):
            raise ValueError("模拟持仓无效")


def review(before, rows, targets, calibrated=None):
    """Long only. Do not count proceeds from future sales as available cash."""
    check_account(before)
    if calibrated is not None and (set(calibrated) != set(SYMBOLS) or
            any(type(v) not in (int, float) or not 0 <= v <= 1 for v in calibrated.values())):
        raise ValueError("置信度校准字段无效")
    if set(targets) != set(SYMBOLS):
        raise ValueError("组合经理必须覆盖完整股票池")
    prices = {r["symbol"]: r["reference_close"] for r in rows}
    equity = total(before, prices)
    cash = before["cash"]
    orders = {}
    for r in rows:
        s = r["symbol"]
        item = targets[s]
        pct = item["target"]
        if (set(item) != {"target", "reason"} or type(pct) is not int or not -1 <= pct <= 25
                or item["reason"] not in REASONS):
            raise ValueError("组合目标无效")
        held = before["positions"][s]["shares"]
        price = prices[s]
        requested = held if pct == -1 else floor(equity * pct / 100 / price)
        delta = requested - held
        if delta > 0:
            # A weak or contrarian signal may only initiate a small research position.
            confidence = min(r["confidence"], calibrated[s]) if calibrated else r["confidence"]
            cap = .03 if r["prediction"] != "up" or confidence < .55 else .25
            room = floor(equity * min(cap, MAX_POSITION_PCT) / price) - held
            delta = max(0, min(delta, room, floor(equity * .05 / price), floor(cash / (price * 1.02))))
            cash -= delta * price * 1.02
        orders[s] = {"qty": delta, "limited": delta != requested - held}
    return orders


def execution_status(qty, reference, bar):
    if not qty:
        return "held"
    if (type(bar["volume"]) is not int or bar["volume"] <= 0
            or not all(type(bar[k]) in (int, float) and isfinite(bar[k]) for k in ("low", "close", "high"))
            or not 0 < bar["low"] <= bar["close"] <= bar["high"]):
        raise ValueError("收盘数据异常，暂停模拟成交")
    if bar["high"] == bar["low"]:
        return "range"
    if abs(qty) > floor(bar["volume"] * US["max_volume_participation_pct"]):
        return "liquidity"
    fill = fill_price(qty, bar["close"])
    if (qty > 0 and fill > reference * 1.02) or (qty < 0 and fill < reference * .98):
        return "deviation"
    return "filled"


def fill_price(qty, close):
    return round(close * (1 + (1 if qty > 0 else -1) * US["slippage_bps"] / 10000), 4)
