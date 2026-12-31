"""Public, immutable daily reports. Only an explicit projection leaves the local workspace."""
from copy import deepcopy
from datetime import date, datetime
from html import escape
import json
import math
from pathlib import Path
import re
from urllib.parse import urlsplit

from agent.opportunities import OpportunityBook
from config import MARKETS, LOG_DIR
from evals.experiments import canonical_hash
from evals.trading_view import PRICE_CACHE, _journal, analysis_logs, build_view, read_ledger, render_html
from evals.metrics import uses_synthetic_data
from evals.public_us_forecasts import (DIRECTORY as US_DIRECTORY, latest_us_reports, public_us_filename,
                                      validate_public_us)
from evals.us_daily_page import render_archive
from scripts.check_repository_secrets import scan_content
from servers.data_quality import market_zone, event_time, market_close

VERSION = "public-paper-report-v1"
REPORT_FILE = re.compile(r"\d{4}-\d{2}-\d{2}\.[0-9a-f]{16}\.json")
MAX_BYTES = 5_000_000


def saved_logs():
    rows = analysis_logs()
    for path in (Path(LOG_DIR) / "pending").glob("*.cn.*.json"):
        try:
            row = json.loads(path.read_text(encoding="utf-8"))
            if row.get("market") == "cn" and not uses_synthetic_data(row):
                rows.append(row)
        except (ValueError, OSError):
            continue
    return rows


def pick(row, keys):
    return {key: deepcopy(row[key]) for key in keys.split() if key in row}


def public_url(value):
    parsed = urlsplit(value or "")
    if parsed.scheme != "https" or parsed.username or parsed.password or parsed.port not in (None, 443):
        return ""
    hosts = ("gov.cn", "eastmoney.com", "cls.cn", "cninfo.com.cn", "sse.com.cn", "szse.cn", "csindex.com.cn")
    if not any(parsed.hostname == host or (parsed.hostname or "").endswith("." + host) for host in hosts):
        return ""
    if re.search(r"(?i)(token|key|secret|password|auth)=", parsed.query):
        return ""
    return value


def public_case(row):
    if not row:
        return None
    result = pick(row, "symbol research_status position_intent thesis thesis_horizon_years thesis_change target_weight entry_condition exit_condition next_review_date")
    result["valuation"] = pick(row.get("valuation", {}), "method bear_price base_price bull_price assumptions")
    if "core_gaps" in row:
        result["core_gaps"] = [pick(gap, "category reason what_to_fetch gap_type") for gap in row["core_gaps"]]
    return result


def sanitize_view(view):
    result = pick(view, "status market as_of_date fetched_at source price_basis fingerprint tracking_start analysis_date analysis_policy message warnings limitations execution_policy")
    if "learning" in view:
        result["learning"] = pick(view["learning"], "version status information_cutoff_at mature_samples pending_samples active_parameter_version strategy_status")
    if 'research_quality' in view:
        result['research_quality'] = [pick(row, 'detected_at reason symbols status') for row in view['research_quality']]
    if view.get("timing"):
        result["timing"] = pick(view["timing"], "version price_as_of_date information_cutoff_at decision_at execution_session execution_at approval_deadline order_type max_price_deviation_pct fill_model")
    if "pending_orders" in view:
        result["pending_orders"] = [pick(row, "symbol action shares status execution_session approval_deadline information_cutoff_at state_recorded_at reference_price max_price_deviation_pct execution_policy") for row in view["pending_orders"]]
    result["portfolio"] = pick(view.get("portfolio", {}), "initial_cash cash total_assets net_pnl net_return_pct realized_pnl unrealized_pnl total_fees total_slippage trade_count position_count journal_reconciled dividend_income cash_receivable")
    if 'equity_accounting' in view:
        result['equity_accounting']=pick(view['equity_accounting'],'version status valuation_price_basis dividend_tax_basis cash_receivable dividend_income pending_shares settled_through message')
    result["portfolio_curve"] = [pick(row, "date total cumulative_return_pct") for row in view.get("portfolio_curve", [])]
    if 'comparison' in view:
        row = view['comparison']
        result['comparison'] = pick(row, 'status message policy_id registered_at start_session index_code index_name source_as_of_date source_checked_at observations methodology comparison_start comparison_end reference_assets portfolio_return_pct benchmark_return_pct cash_ratio_pct all_cash return_gap_pp relative_pnl cash_opportunity_amount')
        result['comparison']['source_url'] = public_url(row.get('source_url'))
        result['comparison']['series'] = [pick(p, 'date portfolio_return_pct benchmark_return_pct cash_return_pct') for p in row.get('series', [])]
    result["positions"] = [pick(row, "symbol name shares avg_cost last_buy_date last_price market_value unrealized_pnl") for row in view.get("positions", [])]
    def trade(row):
        return pick(row, "symbol name trade_date action shares price fee slippage_cost")
    result["trades"] = [trade(row) for row in view.get("trades", [])]
    result["stocks"] = []
    for row in view.get("stocks", []):
        item = pick(row, "symbol name last_close daily_change_pct analysis_date decision_at research_mode tracking_status actual_weight")
        item["series"] = [pick(point, "date open high low close volume ma20 ma60") for point in row.get("series", [])]
        item["tracking_benchmark"] = [pick(point, "date return_pct") for point in row.get("tracking_benchmark", [])]
        item["trades"] = [trade(t) for t in row.get("trades", [])]
        item["decision"] = pick(row["decision"], "symbol name action shares price market_price reason") if row.get("decision") else None
        item["prediction"] = pick(row["prediction"], "symbol direction horizon_days confidence calibrated_confidence calibration_version rationale") if row.get("prediction") else None
        item["investment_case"] = public_case(row.get("investment_case"))
        result["stocks"].append(item)
    result['research_tasks'] = []
    for row in view.get('research_tasks', []):
        task = pick(row, 'task_id symbol category status what_to_fetch review_by opened_at updated_at last_attempt_at attempt_count capture_status recorded_at resolution')
        if 'evidence' in row:
            task['evidence'] = [{**pick(e, 'locator published_at first_seen_at'), 'url': public_url(e.get('url'))} for e in row['evidence']]
        result['research_tasks'].append(task)
    opportunity = view.get("opportunities", {})
    public = pick(opportunity, "status as_of_date message selected_symbols new_candidate_limit selection_mode limitations research_watchlist baseline_review_symbols deferred_research_symbols")
    public["candidates"] = [pick(row, "symbol name status reason theme_ids") for row in opportunity.get("candidates", [])]
    public["excluded_events"] = [pick(row, "event_id reason") for row in opportunity.get("excluded_events", [])]
    public["omitted_theme_ids"] = deepcopy(opportunity.get("omitted_theme_ids", []))
    public["forward_observations"] = [pick(row, "symbol selected_on observation_start price_as_of observed_return_pct status basis") for row in opportunity.get("forward_observations", [])]
    public["themes"] = []
    for row in opportunity.get("themes", []):
        theme = pick(row, "theme_id name possible_symbols status mapping_status")
        theme["judgment"] = pick(row["judgment"], "assessment durability horizon_months priority mechanism counterargument validation_needed invalidation_condition beneficiary_symbols") if row.get("judgment") else None
        theme["events"] = [{**pick(event, "event_id title source_kind published_at"), "url": public_url(event.get("url"))} for event in row.get("events", [])]
        public["themes"].append(theme)
    result["opportunities"] = public
    return result


def ledger_as_of(ledger, day):
    initial = MARKETS["cn"]["initial_cash"]
    current_cash, quantities, _ = _journal(ledger, initial)
    if abs(current_cash - ledger["cash"]) > .02 or quantities != {row["symbol"]: row["shares"] for row in ledger["positions"]}:
        raise ValueError("账本未对账，停止公开收益")
    from agent.corporate_actions import replay
    cutoff=market_close(day,'cn').replace(hour=23,minute=59,second=59)
    snapshot={**ledger,'trades':[r for r in ledger['trades'] if r['trade_date']<=day], 'as_of_date':day}
    snapshot['corporate_actions']=[r for r in ledger.get('corporate_actions',[]) if event_time(r['known_at'],'cn')<=cutoff]
    for key in ('corporate_settlements','corporate_refreshes'):
        snapshot[key]=[r for r in ledger.get(key,[]) if event_time(r['recorded_at'],'cn')<=cutoff]
    state=replay(snapshot,initial,day)
    return {**snapshot,'cash':state['cash'],'positions':state['positions']}


def report_days(logs=None, book=None):
    logs = saved_logs() if logs is None else logs
    book = book or OpportunityBook()
    snapshots = book._read("SELECT payload FROM snapshots ORDER BY rowid")
    def day(row):
        timing = row.get("timing", {})
        return str(timing.get("decision_at") or timing.get("information_cutoff_at") or row.get("information_cutoff_at") or row.get("as_of_date") or row["date"])[:10]
    return sorted({day(row) for row in logs} | {day(row) for row in snapshots})


def make_report(day, *, cache=PRICE_CACHE, ledger=None, logs=None, book=None):
    if date.fromisoformat(day) > datetime.now(market_zone("cn")).date():
        raise ValueError("不能公开未来日期报告")
    payload = json.loads(Path(cache).read_text(encoding="utf-8"))
    if canonical_hash(payload["histories"]) != payload.get("fingerprint"):
        raise ValueError("行情缓存指纹不符")
    if payload.get("data_quality") != "live_prices":
        raise ValueError("公开报告只接受真实行情")
    payload["histories"] = {symbol: [row for row in rows if row["date"] <= day] for symbol, rows in payload["histories"].items()}
    payload["histories"] = {symbol: rows for symbol, rows in payload["histories"].items() if rows}
    payload["fingerprint"] = canonical_hash(payload["histories"])
    if payload.get('valuation_histories'):
        if canonical_hash(payload['valuation_histories'])!=payload.get('valuation_fingerprint'):
            raise ValueError('未复权估值价格指纹不符')
        payload['valuation_histories']={s:[r for r in rows if r['date']<=day] for s,rows in payload['valuation_histories'].items()}
        payload['valuation_histories']={s:r for s,r in payload['valuation_histories'].items() if r}
        payload['valuation_fingerprint']=canonical_hash(payload['valuation_histories'])
    logs = saved_logs() if logs is None else logs
    logs = [row for row in logs if not uses_synthetic_data(row) and (row.get("as_of_date") or row.get("date", "")) <= day]
    cutoff = market_close(day, "cn").replace(hour=23, minute=59, second=59)
    logs = [row for row in logs if not row.get("timing") or event_time(row["timing"].get("decision_at") or row["timing"]["information_cutoff_at"], "cn") <= cutoff]
    logs.sort(key=lambda row: (row.get("as_of_date") or row.get("date", ""), {"paper": 2, "pending": 1}.get(row.get("execution_mode"), 0), row.get("generated_at", "")))
    latest = logs[-1] if logs else {}
    ledger = ledger_as_of(read_ledger() if ledger is None else ledger, day)
    view = build_view(payload, ledger, logs)
    book = book or OpportunityBook()
    snapshots = [row for row in book._read("SELECT payload FROM snapshots ORDER BY rowid") if row["as_of_date"] <= day and (not row.get("information_cutoff_at") or event_time(row.get("discovery_decided_at") or row["information_cutoff_at"], "cn") <= cutoff)]
    if snapshots:
        # Share the existing forward-observation implementation with an as-of-only source.
        class AsOfBook:
            def latest(self):
                return snapshots[-1]
            def _read(self, *args):
                return snapshots
        view["opportunities"] = OpportunityBook.view(AsOfBook(), payload["histories"])
    from agent.investment import ResearchBook
    from agent.research_quality import QualityBook
    view['research_tasks'] = ResearchBook().task_snapshot(cutoff.isoformat())
    QualityBook().annotate(view, logs, cutoff.isoformat())
    if latest.get("timing"):
        from agent.order_queue import OrderQueue
        view["timing"] = latest["timing"]
        view["pending_orders"] = OrderQueue().public_state(day)
        view["analysis_date"] = event_time(latest["timing"].get("decision_at") or latest["timing"]["information_cutoff_at"], "cn").date().isoformat()
    if latest.get("execution_policy"):
        view["execution_policy"] = latest["execution_policy"]
    if latest.get("learning"):
        from agent.learning import public_summary
        view["learning"] = public_summary(latest["learning"])
    from evals.portfolio_comparison import ComparisonBook, build_comparison
    try:
        view['comparison'] = build_comparison(ComparisonBook().context(cutoff.isoformat()), view['as_of_date'],
                                              view['portfolio']['journal_reconciled'])
    except (ValueError, OSError, KeyError):
        view['comparison'] = {'status':'record_invalid','message':'组合基准记录未通过核对，暂不显示相对表现。','series':[]}
    view = sanitize_view(view)
    mode = latest.get("execution_mode", "no_analysis")
    if mode in {"pending", "paper"} and latest.get("queue_plan_hash"):
        from agent.order_queue import OrderQueue
        state = OrderQueue().states_at(day).get(latest["queue_plan_hash"])
        if state:
            mode = {"confirmed": "scheduled", "executing": "scheduled", "filled": "paper", "partially_filled": "paper", "cancelled": "cancelled", "rejected": "cancelled", "expired": "expired", "blocked": "blocked"}.get(state[0], "pending")
    base = {"schema": VERSION, "report_date": day, "analysis_mode": mode,
        "analysis_date": view.get("analysis_date"), "price_date": view.get("as_of_date"),
        "reconstruction": "saved_inputs_and_dated_simulated_trades_not_contemporaneous_publication",
        "source_dataset_hash": latest.get("dataset_fingerprint"), "view": view}
    result = {**base, "content_hash": canonical_hash(base),
              "published_at": datetime.now(market_zone("cn")).isoformat()}
    validate_report(result)
    return result


def validate_report(report):
    if set(report) != {"schema", "report_date", "analysis_mode", "analysis_date", "price_date", "reconstruction", "source_dataset_hash", "view", "content_hash", "published_at"}:
        raise ValueError("公开报告字段不符合白名单")
    if report["schema"] != VERSION or report["view"] != sanitize_view(report["view"]):
        raise ValueError("公开视图包含非公开字段")
    if report["analysis_mode"] not in {"shadow", "paper", "pending", "scheduled", "cancelled", "expired", "blocked", "no_analysis"}:
        raise ValueError("未知分析模式")
    if report["source_dataset_hash"] is not None and (not isinstance(report["source_dataset_hash"], str) or not re.fullmatch(r"[0-9a-f]{64}", report["source_dataset_hash"])):
        raise ValueError("来源身份字段无效")
    if report["price_date"] != report["view"].get("as_of_date") or report["analysis_date"] != report["view"].get("analysis_date"):
        raise ValueError("报告与视图时点不一致")
    day = date.fromisoformat(report["report_date"])
    if day > datetime.now(market_zone("cn")).date():
        raise ValueError("报告日期在未来")
    for field in ("analysis_date", "price_date"):
        if report[field] and date.fromisoformat(report[field]) > day:
            raise ValueError("报告含未来分析或价格")
    datetime.fromisoformat(report["published_at"])
    numeric = set("initial_cash cash total_assets net_pnl net_return_pct realized_pnl unrealized_pnl total_fees total_slippage trade_count position_count shares avg_cost last_price market_value price fee slippage_cost open high low close volume ma20 ma60 total cumulative_return_pct return_pct daily_change_pct last_close market_price horizon_days confidence calibrated_confidence target_weight actual_weight thesis_horizon_years bear_price base_price bull_price new_candidate_limit horizon_months priority observed_return_pct reference_price max_price_deviation_pct mature_samples pending_samples attempt_count".split())
    numeric.update('observations reference_assets portfolio_return_pct benchmark_return_pct cash_ratio_pct return_gap_pp relative_pnl cash_opportunity_amount cash_return_pct dividend_income cash_receivable pending_shares'.split())
    containers = {"", "portfolio", "opportunities", "investment_case", "valuation", "decision", "prediction", "judgment", "timing", "learning", "comparison",'equity_accounting'}
    string_arrays = {"warnings", "limitations", "selected_symbols", "risk_review_symbols", "possible_symbols", "theme_ids", "omitted_theme_ids", "beneficiary_symbols", "research_watchlist", "baseline_review_symbols", "deferred_research_symbols", "symbols"}
    def check(value, key="", depth=0):
        if depth > 12:
            raise ValueError("公开报告嵌套超限")
        if key in numeric and value is not None and (isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)):
            raise ValueError("公开数值字段无效")
        if isinstance(value, dict):
            if key not in containers:
                raise ValueError("公开标量字段不能包含任意对象")
            for name, child in value.items():
                check(child, name, depth + 1)
        elif isinstance(value, list):
            if key in string_arrays and not all(isinstance(child, str) for child in value):
                raise ValueError("公开文本列表无效")
            for child in value:
                check(child, "", depth + 1)
        elif isinstance(value, str) and len(value) > 3000:
            raise ValueError("公开文本超限")
        if key in {"date", "trade_date", "last_buy_date", "as_of_date", "selected_on", "observation_start", "price_as_of", 'comparison_start', 'comparison_end', 'source_as_of_date','settled_through'} and value and date.fromisoformat(value) > day:
            raise ValueError("公开视图包含未来记录")
        if key in {'registered_at','source_checked_at'} and value and event_time(value,'cn').date() > day:
            raise ValueError('公开视图包含未来登记或检查记录')
    check(report["view"])
    base = {key: value for key, value in report.items() if key not in {"content_hash", "published_at"}}
    if report["content_hash"] != canonical_hash(base):
        raise ValueError("公开报告内容指纹不符")
    encoded = json.dumps(report, ensure_ascii=False, allow_nan=False).encode("utf-8")
    if len(encoded) > MAX_BYTES or scan_content("public-report.json", encoded) or re.search(rb"[A-Za-z]:\\|/(?:Users|home)/", encoded):
        raise ValueError("公开报告超限或包含疑似凭据/本机路径，停止发布")
    return encoded


def filename(report):
    return report["report_date"] + "." + report["content_hash"][:16] + ".json"


def write_report(report, root):
    data = validate_report(report)
    path = Path(root) / "reports" / filename(report)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        previous = json.loads(path.read_text(encoding="utf-8"))
        validate_report(previous)
        if previous["content_hash"] != report["content_hash"]:
            raise ValueError("不可覆盖既有报告")
        return path
    path.write_bytes(data)
    return path


def validate_archive_file(relative, content):
    directory, _, name = relative.partition("/")
    if (directory not in {"reports", US_DIRECTORY} or not REPORT_FILE.fullmatch(name)
            or len(content) > MAX_BYTES):
        raise ValueError("公开报告路径或大小无效")
    report = json.loads(content)
    if directory == US_DIRECTORY:
        encoded, expected = validate_public_us(report), public_us_filename(report)
    else:
        encoded, expected = validate_report(report), filename(report)
    if name != expected:
        raise ValueError("报告路径与内容身份不符")
    return report, encoded


def read_archive_reports(root):
    for directory in ("reports", US_DIRECTORY):
        folder = Path(root) / directory
        if folder.is_symlink():
            raise ValueError("公开输入不能使用符号链接")
        for path in sorted(folder.glob("*.json")):
            if path.is_symlink() or not path.is_file() or path.stat().st_size > MAX_BYTES:
                raise ValueError("公开报告路径或大小无效")
            relative = f"{directory}/{path.name}"
            report, encoded = validate_archive_file(relative, path.read_bytes())
            yield relative, report, encoded


def build_site(source, output):
    source, output = Path(source).resolve(), Path(output).resolve()
    if output == source or source in output.parents:
        raise ValueError("站点输出须与公开输入目录分开")
    if output.exists():
        for existing in output.rglob("*"):
            relative = existing.relative_to(output).as_posix()
            generated = relative in {"index.html", "cn.html", "us.html", "manifest.json", ".nojekyll"} or re.fullmatch(r"reports/\d{4}-\d{2}-\d{2}\.html", relative)
            if existing.is_symlink() or (existing.is_file() and not generated):
                raise ValueError("输出目录包含非站点文件，拒绝混入部署包")
    output.mkdir(parents=True, exist_ok=True)
    reports, us_revisions = [], []
    for relative, report, _ in read_archive_reports(source):
        (us_revisions if relative.startswith(US_DIRECTORY + "/") else reports).append(report)
    us_reports = latest_us_reports(us_revisions)
    latest = {}
    for report in sorted(reports, key=lambda row: (row["published_at"], row["content_hash"])):
        latest[report["report_date"]] = report
    entries = []
    for day, report in sorted(latest.items(), reverse=True):
        view = report["view"]
        html = render_html(view).replace('<a href="/">账户总览 ↗</a>', '<span class="muted">公开只读快照</span>')
        label = {"shadow": "只分析 · 未成交建议", "paper": "模拟账本结果", "pending": "待本机确认 · 尚未成交", "scheduled": "已确认 · 等待未来收盘模拟成交", "cancelled": "计划已取消", "expired": "确认已过期", "blocked": "计划需本机复核", "no_analysis": "暂无公司分析"}.get(report["analysis_mode"], "研究结果")
        if report["analysis_mode"] == "scheduled" and view.get("execution_policy") == "autonomous-paper-execution-v1":
            label = "AI已排定 · 等待未来收盘模拟成交"
        banner = f'<div class="note">报告日期 {day} · 行情截至 {report["price_date"] or "未知"} · 最近分析 {report["analysis_date"] or "无"} · {label}<br>发布于 {escape(report["published_at"])}；历史报告由已保存输入重建，未补造新判断或成交。</div>'
        html = html.replace('<div id="error">', banner + '<div id="error">')
        target = output / "reports" / (day + ".html")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(html, encoding="utf-8")
        entries.append({"date": day, "href": "reports/" + day + ".html", "price_date": report["price_date"], "analysis_date": report["analysis_date"], "mode": label})
    manifest = {"schema": VERSION, "reports": entries, "revision_count": len(reports),
                "us_revision": canonical_hash(us_reports)[:16],
                "us_forecasts": [{"date": row["target_session"], "reference_date": row["reference_session"],
                                  "status": "scored" if row["score_observed_at"] else "pending",
                                  "href": "us.html#day-" + row["target_session"]} for row in us_reports]}
    encoded = json.dumps(manifest, ensure_ascii=False).replace("<", "\\u003c")
    templates = Path(__file__).resolve().parent.parent / "dashboard" / "templates"
    template = (templates / "archive.html").read_text(encoding="utf-8")
    cn_page = template.replace("__ARCHIVE_DATA__", encoded)
    (output / "cn.html").write_text(cn_page, encoding="utf-8")
    us_template = (templates / "us_archive.html").read_text(encoding="utf-8")
    daily = render_archive(us_reports, us_template, manifest["us_revision"])
    (output / "us.html").write_text(daily, encoding="utf-8")
    (output / "index.html").write_text(daily if us_reports else cn_page, encoding="utf-8")
    (output / "manifest.json").write_text(encoded, encoding="utf-8")
    (output / ".nojekyll").write_text("", encoding="utf-8")
    return manifest
