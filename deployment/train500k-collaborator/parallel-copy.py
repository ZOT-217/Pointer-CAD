#!/usr/bin/env python3
"""Bounded parallel rsync over an existing explicit, certified file inventory."""

import argparse
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import json
from pathlib import Path
import signal
import subprocess
import threading
import time


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--destination", type=Path, required=True)
    p.add_argument("--file-list", type=Path, required=True)
    p.add_argument("--sizes", type=Path, required=True)
    p.add_argument("--state", type=Path, required=True)
    p.add_argument("--workers", type=int, default=16)
    a = p.parse_args()
    if not 1 <= a.workers <= 32:
        p.error("--workers must be between 1 and 32")
    wanted = set(a.file_list.read_bytes().rstrip(b"\0").split(b"\0"))
    shards = [[] for _ in range(a.workers)]
    sizes = [0] * a.workers
    seen = set()
    # Keep all assets of one record together; balance by trusted logical bytes.
    with a.sizes.open() as stream:
        for line in stream:
            row = json.loads(line)
            files = row["files"]
            i = min(range(a.workers), key=lambda j: (sizes[j], j))
            for f in files:
                rel = Path(f["path"])
                if rel.is_absolute() or ".." in rel.parts:
                    raise ValueError("inventory path escapes source")
                key = f["path"].encode()
                if key not in wanted or key in seen:
                    raise ValueError("size inventory differs from frozen file list")
                seen.add(key)
                shards[i].append(key)
                sizes[i] += f["bytes"]
    if seen != wanted:
        raise ValueError("incomplete size inventory")
    a.state.mkdir(parents=True, exist_ok=True)
    a.destination.mkdir(parents=True, exist_ok=True)
    lists = []
    for i, paths in enumerate(shards):
        path = a.state / f"worker-{i:02d}.list0"
        path.write_bytes(b"\0".join(sorted(paths)) + b"\0")
        lists.append(path)
    manifest = dict(
        workers=a.workers,
        files=len(seen),
        bytes=sum(sizes),
        shards=[
            dict(worker=i, files=len(s), bytes=sizes[i]) for i, s in enumerate(shards)
        ],
    )
    (a.state / "shards.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(dict(phase="parallel_copy_start", **manifest)), flush=True)
    children = set()
    lock = threading.Lock()
    stopping = threading.Event()

    def stop(signum, frame):
        stopping.set()
        with lock:
            for child in children:
                child.terminate()

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)

    def copy(i):
        with (a.state / f"worker-{i:02d}.log").open("a") as log:
            cmd = [
                "rsync",
                "-r",
                "--partial",
                "--size-only",
                "--stats",
                "--info=progress2",
                "--outbuf=L",
                "--from0",
                "--files-from=" + str(lists[i]),
                str(a.source) + "/",
                str(a.destination) + "/",
            ]
            with lock:
                if stopping.is_set():
                    return i, 130
                child = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
                children.add(child)
            code = child.wait()
            with lock:
                children.discard(child)
        receipt = dict(
            worker=i,
            exit_code=code,
            files=len(shards[i]),
            bytes=sizes[i],
            finished_unix=time.time(),
        )
        (a.state / f"worker-{i:02d}.json").write_text(json.dumps(receipt) + "\n")
        return i, code

    failed = []
    completed = 0
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        pending = {pool.submit(copy, i) for i in range(a.workers)}
        while pending:
            done, pending = wait(pending, timeout=30, return_when=FIRST_COMPLETED)
            for future in done:
                i, code = future.result()
                completed += 1
                if code:
                    failed.append(dict(worker=i, exit_code=code))
            print(
                json.dumps(
                    dict(
                        phase="parallel_copy_progress",
                        completed_workers=completed,
                        total_workers=a.workers,
                        failed=failed,
                        unix=time.time(),
                    )
                ),
                flush=True,
            )
    if failed or stopping.is_set():
        raise SystemExit(
            "Copy interrupted/failed; rerun the same command to retain completed files: "
            + str(failed)
        )
    (a.state / "complete.json").write_text(json.dumps(manifest) + "\n")
    print(
        "Parallel selected-asset copy complete; size verification follows.", flush=True
    )


if __name__ == "__main__":
    main()
