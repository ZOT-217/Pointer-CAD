"""Save this project's current session and worktree without global/private state."""

import datetime, json, os, shutil, sqlite3, subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    dest = ROOT / "outputs/numeric_repair/session-saves" / stamp
    dest.mkdir(parents=True, exist_ok=False)
    sid = os.environ.get("CODEX_THREAD_ID") or os.environ.get("CODEX_SESSION_ID")
    receipt = {
        "session_id": sid,
        "project_root": str(ROOT),
        "destination": str(dest),
        "files": [],
        "errors": [],
    }
    try:
        with sqlite3.connect(
            "file:/root/.codex/state_5.sqlite?mode=ro", uri=True
        ) as con:
            con.row_factory = sqlite3.Row
            row = con.execute(
                "SELECT id,rollout_path,cwd,git_sha,git_branch,updated_at FROM threads WHERE id=?",
                (sid,),
            ).fetchone()
            if row is None:
                raise RuntimeError("Current session metadata missing")
            (dest / "session-metadata.json").write_text(json.dumps(dict(row), indent=2))
            receipt["files"].append("session-metadata.json")
        with (
            Path(row["rollout_path"]).open() as src,
            (dest / "project-transcript.jsonl").open("w") as out,
        ):
            count = 0
            for line in src:
                item = json.loads(line)
                p = item.get("payload", {})
                if item.get("type") == "response_item" and (
                    p.get("type")
                    in (
                        "custom_tool_call",
                        "custom_tool_call_output",
                        "function_call",
                        "function_call_output",
                    )
                    or p.get("type") == "message"
                    and p.get("role") in ("user", "assistant")
                ):
                    out.write(json.dumps(item, ensure_ascii=False) + "\n")
                    count += 1
        receipt.update(transcript_records=count)
        receipt["files"].append("project-transcript.jsonl")
    except Exception as e:
        receipt["errors"].append(repr(e))
    env = dict(os.environ, GIT_CONFIG_GLOBAL="/tmp/unified-v1-repair-gitconfig")
    for args, name in [
        (["rev-parse", "HEAD"], "HEAD.txt"),
        (["status", "--short", "--branch"], "git-status.txt"),
        (["diff", "--binary", "HEAD"], "work-in-progress.patch"),
    ]:
        r = subprocess.run(
            ["git", *args], cwd=ROOT, env=env, capture_output=True, check=True
        )
        (dest / name).write_bytes(r.stdout)
        receipt["files"].append(name)
    for name in ("REPORT.md", "SPECIFICATION.md", "INTEGRATION.md", "RESULTS.json"):
        src = ROOT / "docs/numeric_repair" / name
        if src.exists():
            shutil.copy2(src, dest / name)
            receipt["files"].append(name)
    (dest / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    (dest.parent / "latest.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2))
    if receipt["errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
