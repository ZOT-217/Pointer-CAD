"""Project-scoped adaptation of the recovered non-interrupting saver.
No daemon stop, auth files, full Codex databases, or other sessions are copied.
"""

import argparse, datetime, json, os, shutil, sqlite3, subprocess
from pathlib import Path

ROOT = Path("/mnt/afs/L202500475/experiment/pre500k-contract-freeze-20261103")


def save(session_id, rollout):
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    dest = ROOT / "session-saves" / stamp
    dest.mkdir(parents=True, exist_ok=False)
    receipt = {
        "utc": stamp,
        "session_id": session_id,
        "path": str(dest),
        "method": "project-scoped live transcript and SQLite metadata read transaction",
        "adapted_from": str(ROOT / "source/scripts/save_pre500k_session.py"),
        "files": [],
        "errors": [],
    }
    for name in [
        "REPORT.md",
        "SOURCE_INVENTORY.md",
        "CONFIG.md",
        "SESSION_CONTEXT.md",
        "PROGRESS.md",
        "HANDOFF.md",
        "commits.txt",
        "environment.json",
    ]:
        if (ROOT / name).exists():
            shutil.copy2(ROOT / name, dest / name)
            receipt["files"].append(name)
    # Retain user/assistant messages and tool evidence; omit encrypted reasoning,
    # developer/runtime configuration, and global history databases.
    retained = []
    for line in rollout.read_text().splitlines():
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            continue
        p = item.get("payload", {})
        if item.get("type") == "response_item" and (
            p.get("type")
            in [
                "custom_tool_call",
                "custom_tool_call_output",
                "function_call",
                "function_call_output",
            ]
            or (p.get("type") == "message" and p.get("role") in ["user", "assistant"])
        ):
            retained.append(item)
    assert retained, "No transcript evidence found"
    (dest / "project-transcript.jsonl").write_text(
        "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in retained)
    )
    receipt["files"].append("project-transcript.jsonl")
    receipt["transcript_records"] = len(retained)
    receipt["source_rollout"] = str(rollout)
    receipt["last_source_timestamp"] = retained[-1].get("timestamp")
    with sqlite3.connect("file:/root/.codex/state_5.sqlite?mode=ro", uri=True) as con:
        con.row_factory = sqlite3.Row
        con.execute("BEGIN")
        row = con.execute(
            "SELECT id,rollout_path,created_at,updated_at,cwd,git_sha,git_branch,cli_version FROM threads WHERE id=?",
            (session_id,),
        ).fetchone()
        if row is None:
            raise RuntimeError("Current session metadata missing")
        (dest / "session-metadata.json").write_text(json.dumps(dict(row), indent=2))
    receipt["files"].append("session-metadata.json")
    env = dict(os.environ, GIT_CONFIG_GLOBAL=str(ROOT / "gitconfig"))
    worktree = Path("/mnt/afs/L202500475/Pointer-CAD-contract-freeze-20261103")
    for args, name in [
        (["status", "--short", "--branch"], "git-status.txt"),
        (["diff", "--binary", "HEAD"], "work-in-progress.patch"),
        (["rev-parse", "HEAD"], "HEAD.txt"),
    ]:
        r = subprocess.run(
            ["git", *args], cwd=worktree, env=env, capture_output=True, check=True
        )
        (dest / name).write_bytes(r.stdout)
        receipt["files"].append(name)
    untracked = subprocess.check_output(
        ["git", "ls-files", "--others", "--exclude-standard"],
        cwd=worktree,
        env=env,
        text=True,
    ).splitlines()
    for relative in untracked:
        file = worktree / relative
        if (
            relative.split("/")[0]
            not in ("models", "scripts", "tests", "bin", "config", "configs")
            or file.suffix not in (".py", ".sh", ".json", ".md")
            or file.stat().st_size > 2000000
        ):
            continue
        target = dest / "untracked-source" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(file, target)
        receipt["files"].append("untracked-source/" + relative)
    (dest / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    (ROOT / "session-saves/latest.json").write_text(
        json.dumps(receipt, indent=2) + "\n"
    )
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--session-id", required=True)
    p.add_argument("--rollout", type=Path, required=True)
    a = p.parse_args()
    save(a.session_id, a.rollout)
