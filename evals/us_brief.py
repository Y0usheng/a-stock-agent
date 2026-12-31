"""Small, validated research extracts for the public US daily report."""
from datetime import datetime
import math
import re

from agent.us_focus import SYMBOLS
from scripts.check_repository_secrets import scan_content

# Restrict links to release pages, never other endpoints, userinfo or query parameters.
RELEASES = {
    "NVIDIA Blog": r"https://blogs\.nvidia\.com/blog/[a-z0-9-]+/?",
    "NVIDIA Newsroom": r"https://nvidianews\.nvidia\.com/news/[a-z0-9-]+/?",
    "AMD Investor Relations": r"https://ir\.amd\.com/news-events/press-releases/detail/[0-9]+/[a-z0-9-]+/?",
}
METRICS = ("change_pct", "ma5", "ma20", "ma60", "rsi14")
TERMS = {"MA", "MACD", "RSI", "DIF", "DEA", "HPE", "AMD", "NVDA", "MSFT", "AI", "GPU", "CPU", "EPS", "PE"}


def _safe_note(note):
    return (isinstance(note, str) and re.fullmatch(r"[\u4e00-\u9fffA-Z0-9，。、（）% .+\-/]{5,180}", note)
            and re.search(r"[\u4e00-\u9fff]", note)
            and set(re.findall("[A-Z]+", note)) <= TERMS
            and not re.search(r"\d{7}|//|\.\.|密钥|令牌|口令|密码|凭据|登录|私钥", note))


def _note(value, day):
    # The introductory sentence repeats the date and reference in the header.
    prefix, sep, text = value.partition("：")
    text = (text if sep and day in prefix else value).strip().replace("；", "。")
    return text if _safe_note(text) else None


def _valid_link(url, source):
    return (source in RELEASES and isinstance(url, str) and len(url) <= 240
            and re.fullmatch(RELEASES[source], url)
            and not re.search(r"token|password|secret|[a-z0-9]{32}", url)
            and not scan_content("release.txt", url.encode()))


def _release(event, symbol, cutoff):
    source, url = event.get("source"), event.get("url")
    if (event.get("data_quality") != "live" or event.get("symbol") != symbol
            or not _valid_link(url, source)):
        return None
    for key in ("published_at", "first_seen_at"):
        stamp = datetime.fromisoformat(event[key])
        if stamp.utcoffset() is None or stamp > cutoff:
            return None
    return {"source": source, "url": url, "published_at": event["published_at"]}


def project_research(doc, predictions):
    dataset = doc["input_dataset"]
    news = dataset["news_screen"]
    if "candidates" not in news:  # Older, forecast-only archives
        return None
    cutoff = doc["us_forecast"]["information_cutoff_at"]
    if not news["ok"] or news["offline"] or news["information_cutoff_at"] != cutoff:
        raise ValueError("美股研究资料截止时间不一致")
    snapshots = {row["symbol"]: row for row in dataset["snapshot"]}
    feeds = {row["symbol"]: row for row in news["candidates"]}
    items = []
    for symbol in SYMBOLS:
        snapshot = snapshots[symbol]
        if snapshot["date"] != doc["us_forecast"]["reference_session"]:
            raise ValueError("美股指标日期与冻结参考日不符")
        releases = [_release(e, symbol, datetime.fromisoformat(cutoff)) for e in feeds[symbol]["top_events"]]
        items.append({"symbol": symbol, "releases": [r for r in releases if r],
                      "note": _note(predictions[symbol]["rationale"], doc["us_forecast"]["target_session"]),
                      **{k: snapshot[k] for k in METRICS}})
    feedback = news["forecast_feedback"]
    return {"cutoff": cutoff, "samples": feedback["sample_count"],
            "calibration": feedback["calibration_review"]["status"], "items": items}


def validate_research(data, timestamp, locked_at):
    if (not isinstance(data, dict) or set(data) != {"cutoff", "samples", "calibration", "items"}
            or type(data["samples"]) is not int or not 0 <= data["samples"] <= 100000
            or data["calibration"] not in ("insufficient_data", "comparison_complete")
            or timestamp(data["cutoff"]) > timestamp(locked_at)
            or not isinstance(data["items"], list) or len(data["items"]) != len(SYMBOLS)):
        raise ValueError("美股研究摘要不符合公开协议")
    for symbol, item in zip(SYMBOLS, data["items"]):
        if (not isinstance(item, dict) or set(item) != {"symbol", "releases", "note", *METRICS}
                or item["symbol"] != symbol or (item["note"] is not None and not _safe_note(item["note"]))
                or any(type(item[k]) not in (float, int) or not math.isfinite(item[k]) for k in METRICS)
                or min(item["ma5"], item["ma20"], item["ma60"]) <= 0 or not 0 <= item["rsi14"] <= 100
                or not isinstance(item["releases"], list) or len(item["releases"]) > 3):
            raise ValueError("股票研究字段或指标无效")
        for event in item["releases"]:
            if (not isinstance(event, dict) or set(event) != {"source", "url", "published_at"}
                    or not _valid_link(event["url"], event["source"])
                    or timestamp(event["published_at"]) > timestamp(data["cutoff"])):
                raise ValueError("公司资料链接或时间无效")
