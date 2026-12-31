"""Allowlisted US reports for the same static archive as the A-share reports."""
from datetime import date, datetime
import json
from math import isfinite
from pathlib import Path

from agent.us_focus import SYMBOLS
from agent.us_forecast import OUTCOMES, VERSION as RESEARCH_VERSION, direction, load_forecast, validate_lock
from config import DATA_DIR, LOG_DIR
from evals.experiments import canonical_hash
from evals.us_brief import project_research, validate_research
from evals.public_us_paper import project_paper, validate_paper
from evals.public_us_learning import validate_learning
from scripts.check_repository_secrets import scan_content
from servers.us_research_sources import PRICE_SOURCE, PRICE_SOURCES

DIRECTORY = "us-forecasts"
SCHEMA = "public-us-forecast-v1"
SOURCED_SCHEMA = "public-us-forecast-v2"
DAILY_SCHEMA = "public-us-forecast-v3"
PAPER_SCHEMA = "public-us-forecast-v4"
LEARNING_SCHEMA = "public-us-forecast-v5"
IDENTITY = ("reference_session", "target_session", "horizon_days",
            "target_open_at", "target_close_at", "locked_at")
ROW_KEYS = {"symbol", "reference_close", "prediction", "baseline", "confidence", "target_close"}
LABELS = {"up": "上涨", "down": "下跌", "flat": "持平"}
MAX_US_BYTES = 12288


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
    if report.get("schema") in (SOURCED_SCHEMA, DAILY_SCHEMA, PAPER_SCHEMA, LEARNING_SCHEMA):
        keys.update(("reference_source", "score_source"))
        score_source = report.get("score_source")
        if (report.get("reference_source") not in PRICE_SOURCES
                or (score_source not in PRICE_SOURCES if report.get("score_observed_at") else score_source is not None)):
            raise ValueError("美股公开行情来源无效")
    elif report.get("schema") != SCHEMA:
        raise ValueError("美股公开报告版本无效")
    if report.get("schema") in (DAILY_SCHEMA, PAPER_SCHEMA, LEARNING_SCHEMA):
        keys.add("research")
        validate_research(report.get("research"), _timestamp, report["locked_at"])
    if report.get("schema") in (PAPER_SCHEMA, LEARNING_SCHEMA):
        keys.add("paper")
    if report.get("schema") == LEARNING_SCHEMA:
        keys.add("learning")
    if set(report) != keys:
        raise ValueError("美股公开报告字段超出白名单")
    for key in ("reference_session", "target_session"):
        if date.fromisoformat(report[key]).isoformat() != report[key]:
            raise ValueError("美股公开交易日格式无效")
    for key in ("locked_at", "target_open_at", "target_close_at"):
        _timestamp(report[key])
    if type(report["horizon_days"]) is not int:
        raise ValueError("美股公开预测期无效")
    cutoff = report.get("research", {}).get("cutoff", report["locked_at"])
    validate_lock({**report, "information_cutoff_at": cutoff}, report["locked_at"])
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
    if report["schema"] in (PAPER_SCHEMA, LEARNING_SCHEMA):
        validate_paper(report)
    if report["schema"] == LEARNING_SCHEMA:
        validate_learning(report, _timestamp)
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
    reference_source = doc["data_sources"][0]
    research = project_research(doc, predictions)
    if research:
        report.update(schema=DAILY_SCHEMA, reference_source=reference_source, score_source=None, research=research)
    elif reference_source != PRICE_SOURCE:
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
    if research:
        report["score_source"] = receipt["price_source"]
    elif reference_source != PRICE_SOURCE or receipt["price_source"] != PRICE_SOURCE:
        report.update(schema=SOURCED_SCHEMA, reference_source=reference_source, score_source=receipt["price_source"])
    for row in report["rows"]:
        scored = results[row["symbol"]]
        row["target_close"] = scored["target_close"]
        if (scored["reference_close"], scored["predicted"], scored["confidence"]) != (
                row["reference_close"], row["prediction"], row["confidence"]):
            raise ValueError("美股评分使用了不同的预测")
        actual = direction(scored["target_close"] - scored["reference_close"])
        if (scored["actual"] != actual or scored["correct"] != (actual == row["prediction"])
                or scored["baseline_correct"] != (actual == row["baseline"])):
            raise ValueError("美股评分与冻结价格不符")
    return report


def export_public_us(root, log_dir=LOG_DIR, outcomes=OUTCOMES, paper_root=None, learning_root=None):
    files = []
    if paper_root is None:
        paper_root = DATA_DIR / "us_paper" if outcomes == OUTCOMES else outcomes.parent / "us_paper"
    output = Path(root) / DIRECTORY
    if output.is_symlink() or getattr(output, "is_junction", lambda: False)():
        raise ValueError("美股公开输出目录不可使用链接")
    for path in sorted((log_dir / "shadow").glob("*.us-forecast-v2.us.json")):
        report = project_forecast(path, log_dir, outcomes)
        folder = paper_root / report["target_session"]
        if (folder / "plan.json").exists():
            paper = project_paper(report, folder, log_dir)
            report.update(schema=PAPER_SCHEMA, paper=paper)
            from agent.us_learning import public_snapshot
            summary = public_snapshot(learning_root or paper_root.parent / "us_learning", report)
            if summary:
                report.update(schema=LEARNING_SCHEMA, learning=summary)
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
    """Allow a legacy revision to gain a brief and a pending one to gain its score."""
    latest, briefs, scores = {}, {}, {}
    plans, results, learning = {}, {}, {}
    for report in reports:
        day = report["target_session"]
        previous = latest.get(day)
        if previous and _forecast_identity(report) != _forecast_identity(previous):
            raise ValueError("同一交易日出现冲突的美股冻结预测")
        if "research" in report and briefs.setdefault(day, report["research"]) != report["research"]:
            raise ValueError("同一交易日出现冲突的美股研究摘要")
        if "paper" in report:
            paper = report["paper"]
            if plans.setdefault(day, paper["plan"]) != paper["plan"]:
                raise ValueError("同一交易日出现冲突的模拟计划")
            if paper["result"] and results.setdefault(day, paper["result"]) != paper["result"]:
                raise ValueError("同一交易日出现冲突的模拟结算")
            phase = (day, bool(paper["result"]))
            if "learning" in report and learning.setdefault(phase, report["learning"]) != report["learning"]:
                raise ValueError("同一模拟阶段出现冲突的学习回执")
        if report["score_observed_at"] is not None:
            score = (report["score_observed_at"], report.get("score_source", PRICE_SOURCE),
                     [row["target_close"] for row in report["rows"]])
            if scores.setdefault(day, score) != score:
                raise ValueError("同一交易日出现冲突的美股评分")
        if not previous or _rank(report) > _rank(previous):
            latest[day] = report
    previous = None
    for day, plan in sorted(plans.items()):
        if previous and (previous not in results or results[previous]["after"] != plan["before"]
                         or _timestamp(results[previous]["settled_at"]) > _timestamp(plan["locked_at"])):
            raise ValueError("公开模拟持仓或现金不连续")
        previous = day
    return [latest[day] for day in sorted(latest, reverse=True)]


def _rank(report):
    return (report["score_observed_at"] is not None, "research" in report, "paper" in report,
            bool(report.get("paper", {}).get("result")), "learning" in report)
