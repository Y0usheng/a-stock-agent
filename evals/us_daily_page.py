"""Render the public report solely from validated forecast revisions."""
from datetime import datetime
from html import escape
from zoneinfo import ZoneInfo

from agent.us_forecast import direction
from agent.us_allocation import REASONS, STATES, fill_price, total
from evals.public_us_forecasts import LABELS
from evals.public_us_learning import STATUS
from servers.us_research_sources import PRICE_SOURCE, PRICE_SOURCES

NAMES = {"NVDA": "英伟达", "AMD": "超威半导体", "MSFT": "微软"}
VIEWS = {"up": "看涨", "down": "看跌", "flat": "看平"}
ARROWS = {"up": "↗", "down": "↘", "flat": "→"}
# Short topic names for the issuer links, without copying article text.
TOPICS = {
    "reinstates-jensen": "黄仁勋恢复任职", "ceo-transition": "首席执行官交接",
    "third-quarter": "第三季度财报", "lux-supercomputer": "Lux 超算开放科研使用",
    "acquisition-of-world": "收购 World Labs", "microsoft-ignite": "Azure 与 Windows 加速计算",
    "rev-lebaredian": "美国制造业与自动化", "open-models": "开放模型与科研应用",
    "doe-genesis": "Genesis 科研计划", "agent-safety": "AI 智能体安全",
    "amd-and-hpe": "AMD 与 HPE 合作部署 AI", "quantum": "量子计算进展",
    "healthcare": "医疗领域的 AI 智能体", "gilad-shainer": "数据中心网络互联",
    "grid-data-centers": "数据中心与电网协作", "supply-chains": "美国制造与供应链",
    "perplexity-computer": "Perplexity 与企业生产力", "executive-appointments": "管理层任命与交接",
    "investing-when-models": "AI 模型迭代与企业投入",
}


def _time(stamp, fmt="%m-%d %H:%M"):
    return datetime.fromisoformat(stamp).astimezone(ZoneInfo("Asia/Shanghai")).strftime(fmt)


def _hit(row, key="prediction"):
    return row[key] == direction(row["target_close"] - row["reference_close"])


def _trend(series, portfolio=False):
    """One point per known reference date. No interpolated trading days."""
    if len(series) < 2:
        return '<span class="muted">累计两次结算后展示净值曲线</span>' if portfolio else '<span class="muted">首个参考收盘价</span>'
    pairs = sorted(series.items())[-16:]
    values = [price for _, price in pairs]
    lo, hi = min(values), max(values)
    coords = [(3 + i * 144 / (len(values)-1), 22 if hi == lo else 39 - (v-lo)*34/(hi-lo))
              for i, v in enumerate(values)]
    points = " ".join(f"{x:.1f},{y:.1f}" for x, y in coords)
    dots = "".join(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4"><title>{day} · ${v:.2f}</title></circle>'
                   for (x, y), (day, v) in zip(coords, pairs))
    label = "模拟净资产" if portfolio else "参考日收盘"
    return (f'<figure><svg viewBox="0 0 151 45" role="img" aria-label="最近 {len(pairs)} 个{label}走势">'
            f'<path d="M3 44 L{points} L147 44 Z" fill="currentColor" opacity=".09"/>'
            f'<polyline points="{points}" fill="none" stroke="currentColor" stroke-width="2.2" '
            f'stroke-linejoin="round"/>{dots}</svg>'
            f'<figcaption>{pairs[0][0][5:]} 至 {pairs[-1][0][5:]} · {len(pairs)} 个参考日</figcaption></figure>')


def _view(row):
    kind = row["prediction"]
    return f'<span class="{kind}">{ARROWS[kind]} {VIEWS[kind]}</span>'


def _changes(row, previous):
    if not previous:
        return "首次记录"
    before, after = previous["prediction"], row["prediction"]
    delta = round(100 * row["confidence"]) - round(100 * previous["confidence"])
    view = "方向不变" if before == after else f"{VIEWS[before]} → {VIEWS[after]}"
    return view + (f" · 置信度 {delta:+d} 个百分点" if delta else " · 置信度持平")


def _card(row, item, previous, series):
    symbol = row["symbol"]
    change = ""
    if item:
        pct = item["change_pct"]
        change = f'<span class="{direction(pct)}">{pct:+.2f}%</span>'
    return (f'<div class="stock {symbol}"><div class="between"><h3><i></i>{symbol} '
            f'<small>{NAMES[symbol]}</small></h3><strong>{_view(row)}</strong></div>'
            f'<div class="quote"><div><b>${row["reference_close"]:.2f}</b> {change}'
            f'<div class="confidence">预测置信度 <b>{row["confidence"]:.0%}</b></div></div>{_trend(series)}</div>'
            f'<div class="diff">{_changes(row, previous)}</div></div>')


def _result(report, selected):
    if report is None:
        return '<section class="empty">尚未取得完整的目标日收盘价，暂不评分。</section>'
    rows = []
    for row in report["rows"]:
        price, close = row["reference_close"], row["target_close"]
        actual = direction(close - price)
        verdict = '<span class="hit">✓ 命中</span>' if _hit(row) else '<span class="miss">× 未命中</span>'
        rows.append(f'<tr><th scope="row">{row["symbol"]}</th><td>{_view(row)} · {row["confidence"]:.0%}</td>'
                    f'<td>${price:.2f}</td><td>${close:.2f}</td>'
                    f'<td class="{actual}">{LABELS[actual]} {(close/price-1):+.2%}</td><td>{verdict}</td></tr>')
    day = report["target_session"]
    model = sum(_hit(r) for r in report["rows"])
    baseline = sum(_hit(r, "baseline") for r in report["rows"])
    source = PRICE_SOURCES[report.get("score_source", PRICE_SOURCE)]
    heading = "本期复盘" if day == selected else "最近已评分"
    return (f'<section><div class="between section-title"><h2>{heading} <a href="us.html#day-{day}">{day}</a></h2>'
            f'<span class="score">模型命中 <b>{model}/3</b> <em>基线命中 {baseline}/3</em></span></div>'
            '<div class="table-wrap"><table><thead><tr><th>股票</th><th>开盘前预测</th><th>参考收盘</th>'
            '<th>实际收盘</th><th>实际方向与涨跌</th><th>结果</th></tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table></div>'
            f'<p class="caption">相对 {report["reference_session"]} 收盘价 · 收盘验证来源 {source} · '
            f'评分时间 {_time(report["score_observed_at"])} 北京时间</p></section>')


def _links(item, old):
    seen = {e["url"] for e in old["releases"]} if old else set()
    links = []
    for e in item["releases"]:
        url = e["url"]
        topic = next((v for k, v in TOPICS.items() if k in url), "查看发行人原文")
        tag = '<b>本期新增</b> ' if old and url not in seen else ''
        links.append(f'<a href="{escape(url)}" target="_blank" rel="noopener noreferrer">'
                     f'{tag}{e["published_at"][5:10]} · {escape(e["source"])} · {topic} ↗</a>')
    return "".join(links) or '<span class="muted">本期没有可公开核验的相关公司资料。</span>'


def _research(brief, older, rows, previous):
    if not brief:
        return ""
    old_items = {r["symbol"]: r for r in older.get("research", {}).get("items", [])} if older else {}
    blocks = []
    for item, row in zip(brief["items"], rows):
        sym = item["symbol"]
        old = old_items.get(sym)
        metrics = " · ".join(f'MA{d} {item["ma"+d]:.2f}' for d in ("5", "20", "60"))
        note = escape(item["note"] or "本期仅列示通过核验的指标。")
        comparison = ""
        change = "首次记录" if not older else "上期无可比研究指标"
        if old:
            changes = []
            for period in ("5", "20", "60"):
                key = "ma" + period
                was_above = previous[sym]["reference_close"] > old[key]
                now_above = row["reference_close"] > item[key]
                if was_above != now_above:
                    position = "上方" if now_above else ("下方" if row["reference_close"] < item[key] else "附近")
                    changes.append(f"收盘移至 MA{period} {position}")
            changes.append(f'RSI {old["rsi14"]:.1f} → {item["rsi14"]:.1f}')
            change = " · ".join(changes)
            if old["note"]:
                comparison = (f'<details><summary>上期判断 · {older["target_session"]} · '
                              f'{VIEWS[previous[sym]["prediction"]]} {previous[sym]["confidence"]:.0%}</summary>'
                              f'<p>{escape(old["note"])}</p></details>')
            before = {e["url"] for e in old["releases"]}
            after = {e["url"] for e in item["releases"]}
            if before == after:
                change += " · 资料链接未变"
            else:
                change += f" · 资料新增 {len(after-before)}，移出 {len(before-after)}"
        blocks.append(f'<div class="brief {sym}"><div><h3><i></i>{sym}</h3><small>{NAMES[sym]}</small></div>'
                      f'<div><b>{change}</b><p>{note}</p>'
                      f'<small>{metrics} · RSI(14) {item["rsi14"]:.1f}</small>{comparison}</div>'
                      f'<div class="links">{_links(item, old)}</div></div>')
    review = "历史切分检验样本不足" if brief["calibration"] == "insufficient_data" else "已完成历史切分检验"
    compare = "对比 " + older["target_session"] if older else "首份记录"
    return (f'<section><div class="between section-title"><h2>研究依据与变化</h2><small>{compare}</small></div>'
            '<div class="briefs"><div class="brief labels"><span>股票</span><span>模型判断与反证</span>'
            f'<span>公司资料 · 原文链接</span></div>{"".join(blocks)}</div>'
            f'<p class="caption">信息截止 {_time(brief["cutoff"], "%Y-%m-%d %H:%M:%S")} 北京时间 · '
            f'同跨度已评分样本 {brief["samples"]} 条 · {review}。资料变化按本期与上期入选链接比较。</p></section>')


def _portfolio(report, curve, last):
    paper = report.get("paper")
    if not paper:
        return ('<p class="caption">本期没有冻结的组合计划。上次模拟结算见 '
                f'{last}。</p>' if last else '<p class="caption">本期仅有预测记录，未生成模拟交易计划。</p>')
    plan, result = paper["plan"], paper["result"]
    day = report["target_session"]
    account = result["after"] if result else plan["before"]
    prices = {r["symbol"]: r["target_close" if result else "reference_close"] for r in report["rows"]}
    equity = total(account, prices)
    pnl = equity - plan["initial"]
    if result:
        curve[day] = equity
    count = sum(o["qty"] != 0 for o in plan["orders"].values())
    status = (f'已结算 · {list(result["states"].values()).count("filled")} 笔成交' if result else
              "等待结算" if report["score_observed_at"] else f'{count} 笔待成交' if count else "本期维持原仓")
    valuation = day if result else report["reference_session"]
    metrics = [("模拟净资产", f"${equity:,.2f}"), ("可用现金", f'${account["cash"]:,.2f}'),
               ("持仓市值", f'${equity-account["cash"]:,.2f}'), ("累计盈亏", f'${pnl:+,.2f}'),
               ("累计收益率", f'{pnl/plan["initial"]:+.2%}')]
    numbers = "".join(f'<div><small>{name}</small><b>{amount}</b></div>' for name, amount in metrics)
    lines = []
    for row in report["rows"]:
        s = row["symbol"]
        order, position = plan["orders"][s], account["positions"][s]
        qty, held = order["qty"], position["shares"]
        action = ("买入" if qty > 0 else "卖出") + f" {abs(qty)} 股" if qty else ("持有" if held else "观望")
        note = REASONS[plan["targets"][s]["reason"]]
        if order["limited"]:
            note += " · 风控限额"
        if result and qty:
            state = result["states"][s]
            action += " · " + STATES[state]
            if state == "filled":
                action += f' @ ${fill_price(qty, prices[s]):,.4f}'
        elif qty:
            bound = row["reference_close"] * (1.02 if qty > 0 else .98)
            action += f' · {"≤" if qty > 0 else "≥"} ${bound:,.4f}'
        holding = f'现持 {held} 股'
        if held:
            holding += f' · 成本 ${position["cost"]:,.2f} · 浮盈亏 ${(prices[s]-position["cost"])*held:+,.2f}'
        lines.append(f'<div class="{s}"><b><i></i>{s}</b> {action}<small>{note}</small><small>{holding}</small></div>')
    last_info = ""
    if last and not result:
        last_info = f' · 上次结算 {last}，净资产 ${curve[last]:,.2f}'
    return (
        f'<section class="portfolio"><div class="between section-title"><h2>美元模拟账户 · {day} '
        f'<span class="badge {"done" if result else ""}">{status}</span></h2>'
        f'<small>初始资金 ${plan["initial"]:,.2f} · 按 {valuation} 收盘估值</small></div>'
        f'<div class="balances">{numbers}<div class="equity">{_trend(curve, True)}</div></div>'
        f'<div class="stocks instructions">{"".join(lines)}</div>'
        f'<p class="caption">计划冻结于 {_time(plan["locked_at"], "%Y-%m-%d %H:%M:%S")} 北京时间{last_info}<br>'
        f'按目标日真实收盘价模拟撮合，单边滑点 0.03%，超出限价不成交。计划不计入持仓及收益。'
        f'未计股息与拆股，方向命中率单独统计。</p></section>')


def _learning(report):
    info = report.get("learning")
    if not info:
        return ""
    cards = []
    pending = mature = blocked = 0
    for sym in NAMES:
        stats = info["stocks"].get(sym)
        score = f'{stats["hits"]}/{stats["n"]}' if stats else "暂无记录"
        error = stats and stats["last_error"]
        mistake = (f'最近误判 {error[0][5:]} · {VIEWS[error[1]]}，实际{LABELS[error[2]]}'
                   if error else "尚无误判记录")
        checks = []
        for days in ("5", "20", "60"):
            v = info["opportunities"][sym][days]
            pending += v["pending"]
            mature += v["n"]
            blocked += v["blocked"]
            if v["n"]:
                result = f'平均 {v["mean"]:+.2f}% · 盈利 {v["wins"]}/{v["n"]}'
            else:
                result = "暂无到期结果"
            checks.append(f'<small>{days} 日 · {result} · 待核 {v["pending"]}</small>')
        calibrated = report["paper"]["plan"].get("calibrated")
        adjustment = f'<small>本期校准置信度 {calibrated[sym]:.1%}</small>' if calibrated else ""
        cards.append(f'<div class="{sym}"><i></i><b>{sym}</b>　单日命中 {score}'
                     f'<small>{mistake}</small>{adjustment}<details><summary>观望试仓复盘</summary>'
                     f'{"".join(checks)}</details></div>')
    b = info["benchmark"]
    comparison = '首次结算后对比账户、QQQ、SPY、三股等权和现金。'
    if b:
        parts = [f'{label} {b[k]:+.2f}%' if b[k] is not None else f'{label} 待核验'
                 for k, label in (("account", "账户"), ("QQQ", "QQQ"), ("SPY", "SPY"),
                                  ("equal", "三股等权"), ("cash", "现金"))]
        comparison = f'{b["start"]} 至 {b["end"]}　' + "　".join(parts)
    policy = info["strategy"]
    control = (f' · Brier 误差 {policy["baseline"]:.4f} → {policy["candidate"]:.4f}'
               if policy["baseline"] is not None and policy["candidate"] is not None else "")
    return (f'<section class="learning"><div class="between section-title"><h2>经理复盘</h2>'
            f'<small>单日样本 · 观望试仓已到期 {mature} 项，待核 {pending} 项，未成交 {blocked} 项</small></div>'
            f'<div class="stocks">{"".join(cards)}</div><p class="comparison">{comparison}</p>'
            f'<p>置信度策略 · {"校准已启用" if policy["active"] else "沿用原始预测"} · {STATUS[policy["status"]]}'
            f' · 训练样本 {policy["train"]} 条（至少 30） · 未来验证 {policy["test"]} 条（至少 10）{control}</p>'
            f'<small>每次空仓观望按现金的 1% 独立试算，跟踪 5、20、60 个交易日，不计入账户盈亏。'
            f'基准从首次模拟结算日收盘起算，仅比较价格变化。</small></section>')


def render_archive(reports, template, revision):
    # Iterate from oldest to newest. Only reference prices enter the forecast charts.
    series = {s: {} for s in NAMES}
    sections, options = [], []
    previous, older = {}, None
    scored = []
    curve = {}
    last = None
    for report in reversed(reports):
        day = report["target_session"]
        brief = report.get("research")
        index = {r["symbol"]: r for r in brief["items"]} if brief else {}
        rows = report["rows"]
        stocks = []
        for row in rows:
            sym = row["symbol"]
            series[sym][report["reference_session"]] = row["reference_close"]
            stocks.append(_card(row, index.get(sym), previous.get(sym), series[sym]))
        done = bool(report["score_observed_at"])
        if done:
            scored.append(report)
        cutoff = datetime.fromisoformat(report["score_observed_at"] or report["locked_at"])
        available = [r for r in scored if datetime.fromisoformat(r["score_observed_at"]) <= cutoff]
        actual = _result(available[-1] if available else None, day)
        count = 3 * len(available)
        model = sum(_hit(row) for r in available for row in r["rows"])
        baseline = sum(_hit(row, "baseline") for r in available for row in r["rows"])
        stats = (f'已评分 {count} 个方向 · 模型命中 {model}/{count}（{model/count:.1%}） · '
                 f'基线命中 {baseline}/{count}（{baseline/count:.1%}）' if count else '暂无已评分样本')
        status = "已评分" if done else "待评分"
        source = PRICE_SOURCES[report.get("reference_source", PRICE_SOURCE)]
        options.append(f'<option value="{day}">{day} · {status}</option>')
        hidden = "" if day == reports[0]["target_session"] else " hidden"
        portfolio = _portfolio(report, curve, last) + _learning(report)
        if day in curve:
            last = day
        sections.append(
            f'<article data-day="{day}"{hidden}>{portfolio}<div class="between section-title"><h2>盘前预测 '
            f'<time>{day}</time> <span class="badge {"done" if done else ""}">{status}</span></h2>'
            f'<small>冻结于 {_time(report["locked_at"], "%Y-%m-%d %H:%M:%S")} 北京时间</small></div>'
            f'<div class="stocks">{"".join(stocks)}</div>'
            f'<p class="caption">参考日 {report["reference_session"]} · {source} · 美元收盘价及当日涨跌 · '
            f'预测跨度 {report["horizon_days"]} 个交易日 · 目标收盘 {_time(report["target_close_at"], "%Y-%m-%d %H:%M")} 北京时间</p>'
            f'{actual}{_research(brief, older, rows, previous)}'
            f'<section class="summary"><strong>累计复盘</strong> {stats}</section></article>')
        previous, older = {r["symbol"]: r for r in rows}, report
    return (template.replace("__REVISION__", revision)
            .replace("__DATES__", "".join(reversed(options)))
            .replace("__REPORTS__", "".join(reversed(sections)) or '<p>还没有发布真实研究报告。</p>'))
