"""导出、验证并发布虚拟账户的公开日报；不复制数据库、登录缓存或模型输入。"""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from urllib.request import getproxies

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from agent.subscription import subscription_workspace
from config import DATA_DIR, ROOT
from evals.public_reports import (MAX_BYTES, build_site, make_report, read_archive_reports,
                                 report_days, validate_archive_file, write_report)
from evals.public_us_forecasts import (DIRECTORY as US_DIRECTORY, export_public_us, latest_us_reports,
                                      public_us_filename, validate_public_us)

BRANCH = "public-reports"


def command(args, *, data=None, env=None, timeout=90):
    environment = dict(os.environ) if env is None else dict(env)
    for scheme, proxy in getproxies().items():
        if scheme in {"http", "https"}:
            environment.setdefault(scheme.upper() + "_PROXY", proxy)
    result = subprocess.run(args, input=data, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                            cwd=ROOT, env=environment, timeout=timeout)
    if result.returncode:
        raise RuntimeError("发布命令失败；检查网络、GitHub登录、分支更新冲突或Pages工作流状态。原始认证输出未记录。")
    return result.stdout


def read_public_files(root):
    files = {relative: data for relative, _, data in read_archive_reports(root)}
    if not files:
        raise ValueError("没有可发布的真实报告")
    return files


def publish(root, repository, *, deploy=True, expected_us=None):
    # Explicit destination binding: never silently push to another repository.
    remote = command(["git", "remote", "get-url", "origin"]).decode().strip().removesuffix(".git")
    if remote not in {"https://github.com/" + repository, "git@github.com:" + repository}:
        raise ValueError("origin与指定发布仓库不一致")
    files = read_public_files(root)
    if expected_us is not None:
        # A dedicated US sync must never add unrelated staged files, even valid CN reports.
        files = {name: files[name] for name in expected_us}
        if files != expected_us:
            raise ValueError("美股暂存内容与本轮校验结果不一致")
    heads = command(["git", "ls-remote", "--heads", "origin", "refs/heads/" + BRANCH]).decode().strip()
    parent = heads.split()[0] if heads else None
    existing = {}
    if parent:
        command(["git", "fetch", "--no-tags", "origin", "refs/heads/" + BRANCH])
        entries = command(["git", "ls-tree", "-r", "-z", parent]).split(b"\0")
        if len(entries) > 5001:
            raise ValueError("公开历史数量超限，请先归档")
        for entry in entries:
            if not entry:
                continue
            metadata, name = entry.split(b"\t", 1)
            mode, kind, oid = metadata.split()
            path = name.decode()
            if mode != b"100644" or kind != b"blob":
                raise ValueError("公开分支包含不属于日报协议的文件")
            if int(command(["git", "cat-file", "-s", oid.decode()])) > MAX_BYTES:
                raise ValueError("公开报告大小超限")
            data = command(["git", "cat-file", "blob", oid.decode()])
            validate_archive_file(path, data)
            existing[path] = data
    additions = {path: data for path, data in files.items() if path not in existing}
    latest_us_reports([json.loads(data) for path, data in (existing | additions).items()
                       if path.startswith(US_DIRECTORY + "/")])
    if additions:
        with subscription_workspace() as temporary:
            environment = {**os.environ, "GIT_INDEX_FILE": str(temporary / "publication.index")}
            command(["git", "read-tree", parent] if parent else ["git", "read-tree", "--empty"], env=environment)
            for path, data in additions.items():
                oid = command(["git", "hash-object", "-w", "--stdin"], data=data, env=environment).decode().strip()
                command(["git", "update-index", "--add", "--cacheinfo", "100644," + oid + "," + path], env=environment)
            tree = command(["git", "write-tree"], env=environment).decode().strip()
            args = ["git", "commit-tree", tree] + (["-p", parent] if parent else [])
            commit = command(args, data=f"Publish {len(additions)} frozen public reports\n".encode(), env=environment).decode().strip()
            # Normal fast-forward push. A concurrent publisher is rejected, never forced.
            command(["git", "push", "origin", commit + ":refs/heads/" + BRANCH])
    if deploy:
        binary = shutil.which("gh")
        if not binary and os.name == "nt":
            candidate = Path(os.environ.get("ProgramFiles", "C:/Program Files")) / "GitHub CLI" / "gh.exe"
            binary = str(candidate) if candidate.is_file() else None
        if not binary:
            raise ValueError("报告已推送；需要安装GitHub CLI后触发部署")
        command([binary, "workflow", "run", "pages.yml", "--repo", repository, "--ref", "main"])
    return {"status": "published", "new_revisions": len(additions), "branch": BRANCH,
            "deployment_requested": deploy, "site": "https://" + repository.split("/")[0] + ".github.io/" + repository.split("/")[1] + "/"}


def sync_us():
    """Publish existing, verified US records without invoking a model or a trading path."""
    root = DATA_DIR / "us-public-export"
    if root.is_symlink() or getattr(root, "is_junction", lambda: False)():
        raise ValueError("美股公开暂存目录不能使用链接")
    reports = export_public_us(root)
    expected = {f"{US_DIRECTORY}/{public_us_filename(row)}": validate_public_us(row) for row in reports}
    result = publish(root, "Y0usheng/a-stock-agent", expected_us=expected)
    return {**result, "latest": max(r["target_session"] for r in reports), "us_forecasts": len(reports),
            "us_scored": sum(r["score_observed_at"] is not None for r in reports)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    export = sub.add_parser("export")
    export.add_argument("--date")
    export.add_argument("--all-saved-dates", action="store_true")
    export.add_argument("--output", type=Path, default=DATA_DIR / "public-export")
    export_us = sub.add_parser("export-us", help="导出已有的美股只读预测及已核验评分")
    export_us.add_argument("--output", type=Path, default=DATA_DIR / "public-export")
    sub.add_parser("sync-us", help="仅同步已核验的美股预测、研究摘要和评分至公开分支并触发 Pages")
    build = sub.add_parser("build")
    build.add_argument("--source", type=Path, default=DATA_DIR / "public-export")
    build.add_argument("--output", type=Path, default=DATA_DIR / "pages-preview")
    upload = sub.add_parser("publish")
    upload.add_argument("--source", type=Path, default=DATA_DIR / "public-export")
    upload.add_argument("--repo", default="Y0usheng/a-stock-agent")
    upload.add_argument("--no-deploy", action="store_true", help="仅首次初始化公开分支时使用")
    args = parser.parse_args()
    try:
        if args.command == "export":
            if bool(args.date) == args.all_saved_dates:
                raise ValueError("选择--date或--all-saved-dates其中一个")
            days = report_days() if args.all_saved_dates else [args.date]
            paths = [write_report(make_report(day), args.output) for day in days]
            output = {"status": "exported", "dates": days, "revisions": len(paths), "orders_submitted": 0}
        elif args.command == "export-us":
            reports = export_public_us(args.output)
            output = {"status": "exported", "us_forecasts": len(reports),
                      "us_scored": sum(row["score_observed_at"] is not None for row in reports)}
        elif args.command == "sync-us":
            output = sync_us()
        elif args.command == "build":
            manifest = build_site(args.source, args.output)
            output = {"status": "built", "dates": [row["date"] for row in manifest["reports"]],
                      "us_dates": [row["date"] for row in manifest["us_forecasts"]], "output": str(args.output)}
        else:
            output = publish(args.source, args.repo, deploy=not args.no_deploy)
        print(json.dumps(output, ensure_ascii=False, indent=2))
        return 0
    except (ValueError, OSError, RuntimeError, subprocess.SubprocessError, KeyError, TypeError) as exc:
        # No raw network/authentication errors or source contents reach a public log.
        message = str(exc) if isinstance(exc, ValueError) else "发布未完成；检查本机数据、登录、网络或工作流，不输出原始内容。"
        print(json.dumps({"status": "failed", "message": message}, ensure_ascii=False))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
