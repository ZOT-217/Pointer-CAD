"""Independent GPU shards, adapted from the existing Image+PC→CQ launcher.

Same modulo-record partition, per-worker CUDA visibility, persistent worker logs,
resume of committed outcomes, and canonical-order merge. No training/DDP reducer.
PCAD executes CAD between actions because subsequent pointers need generated state.
"""

import fcntl
import json
import os
import signal
import subprocess
import sys
import time

from pcad_extended.inference.generation import put, key, select_records
from pcad_extended.inference.cli import parser, configuration, positive


def prepare(records, output, config, workers):
    keys = [key(r) for r in records]
    if len({tuple(k) for k in keys}) != len(keys):
        raise ValueError("duplicate_cohort")
    put(
        output / "deployment.json",
        dict(
            inference=config, workers=workers, partition="original_order_modulo_world"
        ),
        immutable=True,
    )
    put(output / "selected_keys.json", keys, immutable=True)
    for rank in range(workers):
        path = output / "inputs" / f"shard-{rank}.jsonl"
        path.parent.mkdir(exist_ok=True)
        data = "".join(
            json.dumps(r, ensure_ascii=False) + "\n" for r in records[rank::workers]
        )
        if path.exists() and path.read_text() != data:
            raise ValueError("existing_shard_differs")
        if not path.exists():
            path.write_text(data)
    return keys


def merge(output, keys, workers):
    found = {}
    for rank in range(workers):
        shard = output / f"shard-{rank}"
        summary = json.loads((shard / "summary.json").read_text())
        rows = (
            [
                json.loads(line)
                for line in (shard / "generations.jsonl").read_text().splitlines()
                if line.strip()
            ]
            if (shard / "generations.jsonl").exists()
            else []
        )
        if (
            not summary["all_records_attempted"]
            or [r["key"] for r in rows] != keys[rank::workers]
        ):
            raise ValueError("incomplete_or_conflicting_shard:" + str(rank))
        for row in rows:
            k = tuple(row["key"])
            if k in found:
                raise ValueError("duplicate_prediction")
            found[k] = row
    ordered = [found[tuple(k)] for k in keys]
    tmp = output / "generations.jsonl.partial"
    tmp.write_text(
        "".join(
            json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n" for r in ordered
        )
    )
    tmp.replace(output / "generations.jsonl")
    summary = dict(
        records=len(keys),
        attempted=len(ordered),
        denominator=len(keys),
        all_records_attempted=True,
        completed=sum(r["completed"] for r in ordered),
        valid_brep=sum(r["valid_brep"] for r in ordered),
        geometry_quality_evaluated=False,
        canonical_order=True,
    )
    put(output / "summary.json", summary)
    return summary


def launch(config, output, workers, resume, *, device="cuda"):
    # Process lifecycle/isolated CUDA assignment follows generate_image_point_2gpu.py.
    if device == "cuda":
        import torch

        if torch.cuda.device_count() < workers:
            raise RuntimeError("insufficient_visible_allocated_GPUs")
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        ids = visible.split(",") if visible else [str(i) for i in range(workers)]
        if len(set(ids[:workers])) != workers:
            raise RuntimeError("distinct_GPUs_required")
        put(
            output / f"gpu-allocation-{time.time_ns()}.json",
            [
                dict(
                    logical_index=i,
                    name=torch.cuda.get_device_properties(i).name,
                    total_memory_bytes=torch.cuda.get_device_properties(i).total_memory,
                )
                for i in range(workers)
            ],
        )
    else:
        ids = []
    children = []
    handles = []
    (output / "logs").mkdir(exist_ok=True)
    try:
        for rank in range(workers):
            env = dict(os.environ)
            if device == "cuda":
                env["CUDA_VISIBLE_DEVICES"] = ids[rank]
            args = [
                sys.executable,
                "-u",
                "-m",
                "pcad_extended.inference.cli",
                "--checkpoint",
                config["checkpoint"]["path"],
                "--inputs",
                str(output / "inputs" / f"shard-{rank}.jsonl"),
                "--config",
                str(output / "deployment.json"),
                "--output",
                str(output / f"shard-{rank}"),
                "--device",
                "cuda:0" if device == "cuda" else "cpu",
            ]
            if resume:
                args.append("--resume")
            handle = (output / "logs" / f"shard-{rank}-{time.time_ns()}.log").open("wb")
            handles.append(handle)
            children.append(
                subprocess.Popen(
                    args,
                    env=env,
                    stdout=handle,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            )
        # Stop siblings promptly on a fatal environment/resource failure. Model
        # grammar/CAD failures are durable record outcomes and do not exit workers.
        while any(p.poll() is None for p in children):
            if any(p.poll() not in (None, 0) for p in children):
                raise RuntimeError(
                    "inference_worker_failed; inspect shard logs and resume"
                )
            time.sleep(0.5)
        exits = [p.returncode for p in children]
        put(output / f"worker-exits-{time.time_ns()}.json", exits)
        if any(exits):
            raise RuntimeError("inference_worker_failed")
    finally:
        for p in children:
            if p.poll() is None:
                os.killpg(p.pid, signal.SIGTERM)
        for p in children:
            if p.poll() is None:
                try:
                    p.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(p.pid, signal.SIGKILL)
                    p.wait()
        for h in handles:
            h.close()


def main():
    p = parser()
    p.description = __doc__
    p.add_argument("--workers", type=positive, default=4)
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument("--merge-only", action="store_true")
    a = p.parse_args()
    if a.inputs or a.config:
        raise ValueError("parallel_parent_requires_index_or_record")
    if a.device not in ("cuda", "cuda:0", "cpu"):
        raise ValueError("use_CUDA_VISIBLE_DEVICES_to_select_GPUs")
    output = a.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".writer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        config = configuration(a)
        # On resume, reuse already stripped inputs; never reopen GT supervision.
        if (output / "deployment.json").exists():
            put(
                output / "deployment.json",
                dict(
                    inference=config,
                    workers=a.workers,
                    partition="original_order_modulo_world",
                ),
                immutable=True,
            )
            keys = json.loads((output / "selected_keys.json").read_text())
            if not (a.resume or a.prepare_only or a.merge_only):
                raise ValueError("existing_run_requires_resume")
        else:
            records = select_records(
                a.index, a.record, max_records=a.max_records, keys_json=a.keys_json
            )
            keys = prepare(records, output, config, a.workers)
        if a.prepare_only:
            print(
                json.dumps(
                    dict(
                        prepared=len(keys), workers=a.workers, generation_started=False
                    )
                )
            )
            return

        def interrupted(signum, frame):
            raise KeyboardInterrupt(f"received signal {signum}")

        signal.signal(signal.SIGTERM, interrupted)
        if not a.merge_only:
            launch(
                config,
                output,
                a.workers,
                a.resume,
                device="cpu" if a.device == "cpu" else "cuda",
            )
        print(json.dumps(merge(output, keys, a.workers)))


if __name__ == "__main__":
    main()
