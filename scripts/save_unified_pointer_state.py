"""Save this project's current session and source without global account data."""

import argparse
import datetime
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--session-id", required=True)
    p.add_argument("--project-root", type=Path, required=True)
    p.add_argument("--worktree", type=Path, required=True)
    a = p.parse_args()
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    dest = a.project_root / "session-saves" / stamp
    dest.mkdir(parents=True, exist_ok=False)
    with sqlite3.connect("file:/root/.codex/state_5.sqlite?mode=ro", uri=True) as con:
        con.row_factory = sqlite3.Row
        row = con.execute(
            "SELECT id,rollout_path,cwd,git_sha,git_branch FROM threads WHERE id=?",
            (a.session_id,),
        ).fetchone()
        if row is None:
            raise ValueError("project session not found")
        meta = dict(row)
    (dest / "session-metadata.json").write_text(json.dumps(meta, indent=2))
    kept = []
    for line in Path(meta["rollout_path"]).read_text().splitlines():
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            continue
        data = item.get("payload", {})
        if item.get("type") == "response_item" and (
            data.get("type")
            in (
                "function_call",
                "function_call_output",
                "custom_tool_call",
                "custom_tool_call_output",
            )
            or (
                data.get("type") == "message"
                and data.get("role") in ("user", "assistant")
            )
        ):
            kept.append(item)
    if not kept:
        raise ValueError("no project transcript evidence")
    (dest / "project-transcript.jsonl").write_text(
        "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in kept)
    )
    env = dict(os.environ, GIT_CONFIG_GLOBAL=str(a.project_root / "gitconfig"))
    for args, name in (
        (["status", "--short", "--branch"], "git-status.txt"),
        (["diff", "--binary", "HEAD"], "work-in-progress.patch"),
        (["rev-parse", "HEAD"], "HEAD.txt"),
    ):
        (dest / name).write_bytes(
            subprocess.check_output(["git", *args], cwd=a.worktree, env=env)
        )
    for relative in subprocess.check_output(
        ["git", "ls-files", "--others", "--exclude-standard"],
        cwd=a.worktree,
        env=env,
        text=True,
    ).splitlines():
        source = a.worktree / relative
        if (
            relative.split("/")[0]
            not in ("models", "scripts", "tests", "bin", "docs", "configs")
            or source.stat().st_size > 2000000
        ):
            continue
        target = dest / "untracked-source" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    for name in ("REPORT.md", "HANDOFF.md", "BASE.json", "commits.txt"):
        if (a.project_root / name).is_file():
            shutil.copy2(a.project_root / name, dest / name)
    receipt = dict(
        path=str(dest), session_id=a.session_id, transcript_records=len(kept), utc=stamp
    )
    (dest / "receipt.json").write_text(json.dumps(receipt, indent=2))
    (a.project_root / "session-saves/latest.json").write_text(
        json.dumps(receipt, indent=2)
    )
    print(json.dumps(receipt))


if __name__ == "__main__":
    main()
