"""Forward-only trials of the US manager's bounded confidence calibration proposals."""
import json
from pathlib import Path

from agent.analysis import write_log
from agent import strategy_evolution as evolution
from evals.calibration import calibration_metrics, fit_histogram_calibrator, apply_calibrator
from evals.experiments import canonical_hash
from servers.data_quality import event_time

PROPOSALS = {"keep": None, "calibrate_5": 5, "calibrate_10": 10}
MIN_TRAIN, MIN_TEST = 30, 10


def stamp(value):
    return event_time(value, "us")


def store_record(path, data):
    write_log(path, {**data, "fingerprint": canonical_hash(data)})


def read_record(path):
    if path.is_symlink():
        raise ValueError("学习文件路径无效")
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.pop("fingerprint") != canonical_hash(data):
        raise ValueError("学习记录校验失败")
    return data


def _brier(rows, strategy=None):
    return calibration_metrics(apply_calibrator(rows, strategy) if strategy else rows)["brier_score"]


def _future(ready, after):
    # Never split stocks belonging to the same decision. The same holdout is not reused.
    return [r for r in ready if stamp(r["locked_at"]) > stamp(after)]


def _rows(batches):
    return [row for r in batches for row in r["rows"]]


def evaluate(home, receipts, cutoff, proposal="keep"):
    """One pending, pre-registered candidate per model and forecast horizon. No account access."""
    home = Path(home)
    root = home / "strategy"
    path = home / "trial.json"
    state = read_record(path) if path.exists() else {}
    if state and stamp(state["checked_at"]) > stamp(cutoff):
        raise ValueError("不得以历史截止时间覆盖最新策略")
    if proposal not in PROPOSALS:
        raise ValueError("不支持的策略提案")
    ready = [r for r in receipts if stamp(r["observed_at"]) <= stamp(cutoff)]
    if len({r["target_session"] for r in ready}) != len(ready):
        raise ValueError("重复的美股学习样本")
    ready.sort(key=lambda r: r["target_session"])
    code = evolution.healthcheck(root, cutoff)
    active = evolution.load(root, code["version"], cutoff) if code.get("version") else None
    trial = state.get("trial")
    action = "idle"
    if code["status"].startswith("rolled_back"):
        trial, action = None, "rolled_back"
    elif active:
        # A later, disjoint live window can also retire a deteriorating policy.
        live = _rows(_future(ready, active["activated_at"]))[-30:]
        if len(live) >= MIN_TEST and _brier(live, active["parameters"]["calibrator"]) > _brier(live) + .01:
            store_record(home / "performance-rollback.json",
                         {"id": active["id"], "checked_at": cutoff, "count": len(live),
                          "active_brier": _brier(live, active["parameters"]["calibrator"]), "raw_brier": _brier(live)})
            write_log(root / "active.json", {"active": None, "previous": None})
            active, trial, action = None, None, "rolled_back"
    if trial and trial["incumbent"] != (active["id"] if active else None):
        # An activation may have completed before the trial receipt was persisted.
        trial = None
    n = len(_rows(ready))
    info = {"status": "insufficient_data" if n < MIN_TRAIN else "awaiting_proposal",
            "train": n, "test": 0, "baseline": None, "candidate": None}
    if action == "rolled_back":
        info["status"] = action
    elif trial:
        training = [r for r in ready if stamp(r["observed_at"]) <= stamp(trial["proposed_at"])]
        if canonical_hash(training) != trial["training_hash"]:
            raise ValueError("训练数据发生变化，停止策略试验")
        future = _future(ready, trial["proposed_at"])
        rows = _rows(future)
        info.update(status="testing", train=trial["train"], test=len(rows))
        if len(rows) >= MIN_TEST:
            baseline = _brier(rows, active["parameters"]["calibrator"] if active else None)
            candidate = _brier(rows, trial["calibrator"])
            validation = {"status": "rejected", "train_count": trial["train"], "test_count": len(rows),
                          "baseline_brier": baseline, "candidate_brier": candidate, "raw_brier": _brier(rows),
                          "proposed_at": trial["proposed_at"], "train_last_observed": trial["last_observed"],
                          "test_first_decision": min((r["locked_at"] for r in future), key=stamp),
                          "test_last_observed": max((r["observed_at"] for r in future), key=stamp),
                          "test_hash": canonical_hash(future), "training_hash": trial["training_hash"]}
            info.update(status="rejected", baseline=baseline, candidate=candidate)
            if candidate + .01 < min(baseline, validation["raw_brier"]):
                validation["status"] = "adopted"
                params = {"calibrator": trial["calibrator"], "validation": validation,
                          "validated_until": future[-1]["target_session"], "method": "us_forward_histogram"}
                params["version"] = canonical_hash(params)
                code = evolution.deploy(params, root, cutoff, market="us")
                active = evolution.load(root, code["version"], cutoff)
                info["status"] = "activated"
            store_record(home / "experiments" / (canonical_hash(validation) + ".json"),
                         {"trial": trial, "evaluation": validation})
            trial = None
    elif n >= MIN_TRAIN and PROPOSALS[proposal]:
        calibration = fit_histogram_calibrator(_rows(ready), bins=PROPOSALS[proposal])
        evolution.checked_function(evolution.render(calibration), calibration)
        trial = {"proposed_at": cutoff, "calibrator": calibration, "proposal": proposal, "train": n,
                 "training_hash": canonical_hash(ready), "incumbent": active["id"] if active else None,
                 "last_observed": max((r["observed_at"] for r in ready), key=stamp)}
        info.update(status="testing")
    info["active"] = bool(active)
    store_record(path, {"trial": trial, "checked_at": cutoff, "info": info,
                        "active_id": active["id"] if active else None})
    if action == "rolled_back":
        print("美股置信度策略已回滚，需复核本地学习记录。")
    return info, active


def effective_confidence(active, rows):
    if not active:
        return None
    calibrate = evolution.checked_function(active["source"], active["parameters"]["calibrator"])
    return {r["symbol"]: round(calibrate(r["confidence"]), 6) for r in rows}
