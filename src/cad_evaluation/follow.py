"""Evaluate a growing One-shot JSONL using the existing isolated CAD pool."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import time

from . import contract as c, sandbox
from .evaluate_cadquery import evaluate_record


def next_row(stream):
    """A live writer may have flushed only part of a JSON line."""
    position = stream.tell()
    line = stream.readline()
    if not line.endswith("\n"):
        stream.seek(position)
        return None
    return json.loads(line)


def follow(index, generations, done_file, root, workers=2, timeout=60):
    root = Path(root).resolve()
    cohort = c.records(index)
    by_key = c.unique(cohort)
    with c.run_lock(root):
        if (root / "settings.json").exists():
            raise ValueError("Use a new evaluation output directory")
        options = {
            "python": sandbox.CAD_PYTHON,
            "timeout": timeout,
            "cpu_seconds": 45,
            "memory_gb": 6,
        }
        settings = {
            "index": str(Path(index).resolve()),
            "index_sha256": hashlib.sha256(Path(index).read_bytes()).hexdigest(),
            "cohort_records": len(cohort),
            "generations": str(generations),
            "done_file": str(done_file),
            "workers": workers,
            **options,
            "worker_sha256": hashlib.sha256(sandbox.WORKER.read_bytes()).hexdigest(),
            "isolation_probe": sandbox.preflight(),
        }
        c.save(root / "settings.json", settings)
        c.save(root / "ready.json", {"ready": True})
        started = time.monotonic()
        seen, pending, results = set(), {}, {}
        stream = None
        ended = False
        missing = []
        with (
            ThreadPoolExecutor(max_workers=workers) as pool,
            (root / "results.jsonl").open("w") as output,
        ):
            try:
                while True:
                    if stream is None and Path(generations).exists():
                        stream = Path(generations).open()
                    while len(pending) < workers and not ended:
                        row = next_row(stream) if stream else None
                        if row is None:
                            if Path(done_file).exists():
                                # Re-read after observing producer completion to close the EOF race.
                                row = next_row(stream) if stream else None
                                if row is None:
                                    ended = True
                                    missing = [
                                        r for r in cohort if c.key(r) not in seen
                                    ]
                                    break
                            else:
                                break
                        generated = c.generation(row)
                        k = c.key(generated)
                        if k not in by_key or k in seen:
                            raise ValueError(
                                f"Unknown or duplicate generated record: {k}"
                            )
                        seen.add(k)
                        if generated.get("status") != "generated":
                            # Error placeholders are not executable model predictions.
                            generated["program_path"] = None
                        future = pool.submit(
                            evaluate_record, by_key[k], generated, root, options
                        )
                        pending[future] = k
                    while ended and missing and len(pending) < workers:
                        record = missing.pop(0)
                        pending[
                            pool.submit(evaluate_record, record, None, root, options)
                        ] = c.key(record)
                    changed = False
                    for future in list(pending):
                        if future.done():
                            k = pending.pop(future)
                            result = future.result()
                            results[k] = result
                            output.write(json.dumps(result, allow_nan=False) + "\n")
                            output.flush()
                            changed = True
                            print(
                                json.dumps(
                                    {
                                        "evaluated": len(results),
                                        "total": len(cohort),
                                        "key": k,
                                        "failure_stage": result["failure_stage"],
                                        "iou": result["iou"],
                                    }
                                ),
                                flush=True,
                            )
                    complete = ended and not pending and not missing
                    if changed or complete:
                        ordered = [
                            results[c.key(r)] for r in cohort if c.key(r) in results
                        ]
                        c.save(
                            root / "summary.json",
                            {
                                **c.aggregate(ordered),
                                "cohort_records": len(cohort),
                                "evaluated_records": len(results),
                                "pending_records": len(cohort) - len(results),
                                "complete": complete,
                                "denominator_note": "Interim rates use evaluated records; final rates include all cohort records and missing generations.",
                                "wall_seconds": time.monotonic() - started,
                            },
                        )
                    if complete:
                        c.save_rows(
                            root / "results.jsonl", [results[c.key(r)] for r in cohort]
                        )
                        break
                    time.sleep(0.5)
            finally:
                if stream:
                    stream.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--index", type=Path, required=True)
    ap.add_argument("--generations", type=Path, required=True)
    ap.add_argument("--done-file", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--timeout", type=int, default=60)
    args = ap.parse_args()
    if not 1 <= args.workers <= 8 or args.timeout <= 0:
        ap.error("workers must be 1..8 and timeout positive")
    follow(
        args.index,
        args.generations,
        args.done_file,
        args.output,
        args.workers,
        args.timeout,
    )


if __name__ == "__main__":
    main()
