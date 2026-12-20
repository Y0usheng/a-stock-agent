"""Allowlisted US reports for the same static archive as the A-share reports."""
from datetime import date, datetime
from html import escape
import json
from math import isfinite
from pathlib import Path
from zoneinfo import ZoneInfo

from agent.us_focus import SYMBOLS
from agent.us_forecast import OUTCOMES, VERSION as RESEARCH_VERSION, direction, load_forecast, validate_lock
from config import LOG_DIR
from evals.experiments import canonical_hash
from scripts.check_repository_secrets import scan_content
from servers.us_research_sources import PRICE_SOURCE, PRICE_SOURCES

DIRECTORY = "us-forecasts"
SCHEMA = "public-us-forecast-v1"
SOURCED_SCHEMA = "public-us-forecast-v2"
IDENTITY = ("reference_session", "target_session", "horizon_days",
            "target_open_at", "target_close_at", "locked_at")
ROW_KEYS = {"symbol", "reference_close", "prediction", "baseline", "confidence", "target_close"}
LABELS = {"up": "上涨", "down": "下跌", "flat": "持平"}
MAX_US_BYTES = 8192


def _timestamp(value):
    if not isinstance(value, str):
        raise ValueError("美股公开时间戳格式无效")
    parsed = datetime.fromisoformat(value)
    if parsed.utcoffset() is None or parsed.isoformat() != value:
        raise ValueError("美股公开时间戳须包含真实时区")
    return parsed


def _price(value):
    return type(value) in (int, float) and isfinite(value) and value > 0


def validate_public_us(report):
    keys = {*IDENTITY, "schema", "score_observed_at", "rows"}
    if report.get("schema") == SOURCED_SCHEMA:
        keys.update(("reference_source", "score_source"))
        score_source = report.get("score_source")
        if (report.get("reference_source") not in PRICE_SOURCES
                or (score_source not in PRICE_SOURCES if report.get("score_observed_at") else score_source is not None)):
            raise ValueError("美股公开行情来源无效")
    elif report.get("schema") != SCHEMA:
        raise ValueError("美股公开报告版本无效")
    if set(report) != keys:
        raise ValueError("美股公开报告字段超出白名单")
    for key in ("reference_session", "target_session"):
        if date.fromisoformat(report[key]).isoformat() != report[key]:
            raise ValueError("美股公开交易日格式无效")
    for key in ("locked_at", "target_open_at", "target_close_at"):
        _timestamp(report[key])
    if type(report["horizon_days"]) is not int:
        raise ValueError("美股公开预测期无效")
    validate_lock({**report, "information_cutoff_at": report["locked_at"]}, report["locked_at"])
    observed = report["score_observed_at"]
    if observed is not None and _timestamp(observed) < _timestamp(report["target_close_at"]):
        raise ValueError("美股评分早于目标日收盘")
    rows = report["rows"]
    if not isinstance(rows, list) or tuple(row["symbol"] for row in rows) != SYMBOLS:
        raise ValueError("美股公开报告必须完整覆盖受控标的")
    for row in rows:
        if (set(row) != ROW_KEYS or row["prediction"] not in LABELS or row["baseline"] not in LABELS
                or not _price(row["reference_close"]) or type(row["confidence"]) not in (int, float)
                or not 0 <= row["confidence"] <= 1
                or (not _price(row["target_close"]) if observed is not None else row["target_close"] is not None)):
            raise ValueError("美股公开预测或真实收盘字段无效")
    data = json.dumps(report, ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    if len(data) > MAX_US_BYTES or scan_content("public-us-forecast.json", data):
        raise ValueError("美股公开报告未通过凭据扫描或大小检查")
    return data


def public_us_filename(report):
    return report["target_session"] + "." + canonical_hash(report)[:16] + ".json"


def project_forecast(path, log_dir=LOG_DIR, outcomes=OUTCOMES):
    doc = load_forecast(path, log_dir)
    frozen = doc["us_forecast"]
    if doc.get("offline") or doc["graph"]["status"] != "analysis_complete" or not doc["agent_sdk"]["budget"]["usage_complete"]:
        raise ValueError("只有完成独立风控的美股真实预测才可公开")
    predictions = {row["symbol"]: row for row in doc["predictions"]}
    if len(doc["predictions"]) != len(SYMBOLS) or set(predictions) != set(frozen["references"]) or set(predictions) != set(SYMBOLS):
        raise ValueError("预测标的与冻结参考价不一致")
    report = {key: frozen[key] for key in IDENTITY}
    report.update(schema=SCHEMA, score_observed_at=None, rows=[
        {"symbol": symbol, "reference_close": frozen["references"][symbol]["close"],
         "prediction": predictions[symbol]["direction"], "confidence": predictions[symbol]["confidence"],
         "baseline": frozen["references"][symbol]["baseline_direction"], "target_close": None}
        for symbol in SYMBOLS
    ])
    # Keep historical Nasdaq-only reports byte-identical.
    reference_source = doc["data_sources"][0]
    if reference_source != PRICE_SOURCE:
        report.update(schema=SOURCED_SCHEMA, reference_source=reference_source, score_source=None)
    receipt_path = outcomes / (report["target_session"] + ".json")
    if receipt_path.is_symlink():
        raise ValueError("美股评分回执路径无效")
    if not receipt_path.exists():
        return report
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    if (receipt.pop("fingerprint") != canonical_hash(receipt) or receipt["forecast_fingerprint"] != canonical_hash(doc)
            or receipt["protocol"] != RESEARCH_VERSION or receipt["price_source"] not in PRICE_SOURCES
            or any(receipt[key] != report[key] for key in ("reference_session", "target_session", "horizon_days", "locked_at"))):
        raise ValueError("美股评分回执与已冻结预测不匹配")
    results = {row["symbol"]: row for row in receipt["rows"]}
    if len(receipt["rows"]) != len(SYMBOLS) or set(results) != set(SYMBOLS):
        raise ValueError("美股评分结果未覆盖所有标的")
    report["score_observed_at"] = receipt["observed_at"]
    if reference_source != PRICE_SOURCE or receipt["price_source"] != PRICE_SOURCE:
        report.update(schema=SOURCED_SCHEMA, reference_source=reference_source, score_source=receipt["price_source"])
    for row in report["rows"]:
        scored = results[row["symbol"]]
        row["target_close"] = scored["target_close"]
        if (scored["reference_close"], scored["predicted"], scored["confidence"]) != (
                row["reference_close"], row["prediction"], row["confidence"]):
            raise ValueError("美股评分使用了不同的预测")
    return report


def export_public_us(root, log_dir=LOG_DIR, outcomes=OUTCOMES):
    files = []
    output = Path(root) / DIRECTORY
    if output.is_symlink():
        raise ValueError("美股公开输出目录不可使用链接")
    for path in sorted((log_dir / "shadow").glob("*.us-forecast-v2.us.json")):
        report = project_forecast(path, log_dir, outcomes)
        files.append((output / public_us_filename(report), validate_public_us(report), report))
    if not files:
        raise ValueError("没有已保存的美股预测可以发布")
    output.mkdir(parents=True, exist_ok=True)
    for path, data, _ in files:
        if path.is_symlink() or (path.exists() and path.read_bytes() != data):
            raise ValueError("美股公开文件与内容身份不匹配")
        if not path.exists():
            path.write_bytes(data)
    return [report for _, _, report in files]


def _forecast_identity(report):
    return canonical_hash({**{key: report[key] for key in IDENTITY},
                           "reference_source": report.get("reference_source", PRICE_SOURCE), "rows": [
        {key: row[key] for key in ROW_KEYS - {"target_close"}} for row in report["rows"]
    ]})


def latest_us_reports(reports):
    """A later scoring revision may complete an existing forecast without replacing it."""
    latest = {}
    for report in reports:
        day = report["target_session"]
        previous = latest.get(day)
        if previous:
            if _forecast_identity(report) != _forecast_identity(previous):
                raise ValueError("同一交易日出现冲突的美股冻结预测")
            if previous["score_observed_at"] is not None:
                if report["score_observed_at"] is not None and previous != report:
                    raise ValueError("同一交易日出现冲突的美股评分")
                continue
        latest[day] = report
    return [latest[day] for day in sorted(latest, reverse=True)]


def _local_time(value):
    return escape(_timestamp(value).astimezone(ZoneInfo("Asia/Shanghai")).strftime("%Y-%m-%d %H:%M:%S"))


def render_archive(reports, template):
    cards, dates = [], []
    model_hits = baseline_hits = sample_count = 0
    for report in reports:
        day = escape(report["target_session"])
        date_status = "已评分" if report["score_observed_at"] else "待评分"
        dates.append(f'<a href="#day-{day}">{day} · {date_status}</a>')
        rows = []
        hits = 0
        for row in report["rows"]:
            price = row["reference_close"]
            close = row["target_close"]
            label = escape(LABELS[row["prediction"]])
            actual, close_text, change, verdict = "待定", "—", "—", "待评分"
            if close is not None:
                realized = direction(close - price)
                actual = escape(LABELS[realized])
                close_text = f"${close:.2f}"
                change = f"{(close / price - 1):+.2%}"
                hit = row["prediction"] == realized
                verdict = "命中" if hit else "未命中"
                hits += hit
                baseline_hits += row["baseline"] == realized
                sample_count += 1
            rows.append(f'<tr><th scope="row">{escape(row["symbol"])}</th><td>${price:.2f}</td>'
                        f'<td>{label} · {row["confidence"]:.0%}</td><td>{close_text}</td>'
                        f'<td>{actual} {change}</td><td>{verdict}</td></tr>')
        model_hits += hits
        detail = (f'命中 {hits}/{len(rows)} · 行情到齐 {_local_time(report["score_observed_at"])}'
                  if report["score_observed_at"] else '待目标日真实收盘行情到齐后评分')
        sources = '参考价来源 ' + PRICE_SOURCES[report.get("reference_source", PRICE_SOURCE)]
        if report["score_observed_at"]:
            sources += ' · 收盘验证来源 ' + PRICE_SOURCES[report.get("score_source", PRICE_SOURCE)]
        cards.append(f'<section id="day-{day}" class="report"><div class="report-heading">'
                     f'<h2>{day}</h2><span>{date_status}</span></div>'
                     f'<p>参考日 {escape(report["reference_session"])} · 预测跨度 {report["horizon_days"]} 个交易日'
                     f' · 冻结于 {_local_time(report["locked_at"])} · 目标收盘 {_local_time(report["target_close_at"])}</p>'
                     '<div class="table-scroll"><table><thead><tr><th scope="col">股票</th>'
                     '<th scope="col">参考收盘价</th><th scope="col">预测 · 置信度</th><th scope="col">实际收盘价</th>'
                     '<th scope="col">实际方向 · 涨跌</th><th scope="col">评分</th></tr></thead>'
                     f'<tbody>{"".join(rows)}</tbody></table></div><p>{detail}</p><p>{sources}</p></section>')
    stats = (f'{len(reports)} 份预测 · 已评分 {sample_count} 个方向 · 模型命中 {model_hits}/{sample_count}'
             f' · 基线命中 {baseline_hits}/{sample_count}' if sample_count else f'{len(reports)} 份预测 · 暂无评分')
    return (template.replace("__US_STATS__", stats).replace("__US_DATES__", "".join(dates))
            .replace("__US_CARDS__", "".join(cards) or "<p>暂无已发布的美股预测。</p>"))
