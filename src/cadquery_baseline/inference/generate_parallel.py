"""Run independent GPU generation shards and merge results in canonical order."""

import argparse
from collections import Counter
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


from cadquery_baseline.run_io import file_sha256


def put(path, value, *, immutable=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(value, indent=2, ensure_ascii=False) + "\n"
    if immutable and path.exists():
        if path.read_text() != data:
            raise ValueError(f"frozen configuration differs: {path}")
        return
    tmp = path.with_suffix(path.suffix + ".partial")
    tmp.write_text(data)
    tmp.replace(path)


def rows(path):
    with Path(path).open() as f:
        return [json.loads(line) for line in f if line.strip()]


def record_key(row):
    return [row["source"], row["record_key"], row["variant_id"]]


def prepare(config, output):
    """Strip supervision and split deterministically, preserving canonical order."""
    required = [
        "checkpoint",
        "model",
        "point_weights",
        "index",
        "expected_records",
        "index_sha256",
        "checkpoint_sha256",
        "max_new_tokens",
        "seconds_per_program",
    ]
    if any(k not in config for k in required):
        raise ValueError("incomplete deployment configuration")
    if file_sha256(config["index"]) != config["index_sha256"]:
        raise ValueError("canonical cohort hash mismatch")
    if file_sha256(config["checkpoint"]) != config["checkpoint_sha256"]:
        raise ValueError("final checkpoint hash mismatch")
    source = rows(config["index"])
    keys = [record_key(r) for r in source]
    if len(keys) != config["expected_records"] or len({tuple(k) for k in keys}) != len(
        keys
    ):
        raise ValueError("cohort count/identity mismatch")
    gpu_count = config.get("gpu_count", 2)
    if type(gpu_count) is not int or not 1 <= gpu_count <= len(keys):
        raise ValueError("gpu_count must be an integer between 1 and the cohort size")
    sanitized = []
    for r in source:
        assets = r["assets"]
        if len(assets["rgb"]) != 8 or not assets.get("pointcloud_surface"):
            raise ValueError("expected eight RGB views and surface point cloud")
        sanitized.append(
            {
                k: r[k]
                for k in ["source", "record_key", "variant_id", "complete_history"]
            }
            | {"assets": {k: assets[k] for k in ["rgb", "pointcloud_surface"]}}
        )
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    put(output / "deployment.json", config, immutable=True)
    put(output / "selected_keys.json", keys, immutable=True)
    sizes = []
    for i in range(gpu_count):
        shard = sanitized[i::gpu_count]
        path = output / f"inputs/shard-{i}.jsonl"
        path.parent.mkdir(exist_ok=True)
        data = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in shard)
        if path.exists() and path.read_text() != data:
            raise ValueError("existing shard differs")
        if not path.exists():
            path.write_text(data)
        sizes.append(len(shard))
    put(
        output / "cohort.json",
        {
            "records": len(keys),
            "shard_records": sizes,
            "partition": f"original_order_index_modulo_{gpu_count}",
            "index_sha256": config["index_sha256"],
            "generation_inputs": [
                "eight_rgb_views",
                "surface_pointcloud",
                "fixed_training_instruction",
            ],
            "evaluation_requested": False,
        },
        immutable=True,
    )
    return keys


def merge(output, keys):
    """Merge exact shard cohorts in original order; retain failed generations."""
    output = Path(output).resolve()
    config = json.loads((output / "deployment.json").read_text())
    gpu_count = config.get("gpu_count", 2)
    found = {}
    for i in range(gpu_count):
        d = output / f"shard-{i}"
        summary = json.loads((d / "summary.json").read_text())
        actual = rows(d / "generations.jsonl")
        expected = keys[i::gpu_count]
        if (
            not summary.get("all_records_attempted")
            or [r["key"] for r in actual] != expected
        ):
            raise ValueError(
                f"incomplete or conflicting shard {i}; resume it before merging"
            )
        if summary.get("model_load_error"):
            raise ValueError(
                f"shard {i} model load failed: {summary['model_load_error']}"
            )
        for r in actual:
            k = tuple(r["key"])
            if k in found:
                raise ValueError("duplicate shard prediction")
            if not Path(r["program_path"]).is_file():
                raise ValueError("missing generated program file")
            found[k] = r
    merged = output / "generation"
    merged.mkdir(exist_ok=True)
    ordered = []
    for n, k in enumerate(keys):
        r = dict(found[tuple(k)])
        src = Path(r["program_path"])
        dst = merged / f"{n:06d}.py"
        data = src.read_bytes()
        if dst.exists() and dst.read_bytes() != data:
            raise ValueError("existing merged program differs")
        if not dst.exists():
            dst.write_bytes(data)
        r["shard_program_path"] = str(src)
        r["program_path"] = str(dst)
        ordered.append(r)
    tmp = merged / "generations.jsonl.partial"
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in ordered))
    tmp.replace(merged / "generations.jsonl")
    summary = {
        "records": len(ordered),
        "completed": sum(r["completed"] for r in ordered),
        "all_records_attempted": True,
        "status_counts": dict(Counter(r["status"] for r in ordered)),
        "stop_reason_counts": dict(Counter(r["stop_reason"] for r in ordered)),
        "evaluation_run": False,
        "checkpoint": config["checkpoint"],
        "checkpoint_sha256": config["checkpoint_sha256"],
        "canonical_order": True,
    }
    put(merged / "summary.json", summary)
    put(output / "complete.json", summary)
    return summary


def launch(config, output, resume):
    import torch

    gpu_count = config.get("gpu_count", 2)
    detected = torch.cuda.device_count()
    if detected < gpu_count:
        raise RuntimeError(
            f"{gpu_count} visible allocated GPUs required; found {detected}"
        )
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    ids = (
        visible.split(",")[:gpu_count]
        if visible
        else [str(index) for index in range(gpu_count)]
    )
    if len(set(ids)) != gpu_count:
        raise RuntimeError(f"{gpu_count} distinct visible GPUs required")
    info = [
        {
            "logical_index": i,
            "name": torch.cuda.get_device_properties(i).name,
            "total_memory_bytes": torch.cuda.get_device_properties(i).total_memory,
        }
        for i in range(gpu_count)
    ]
    put(output / f"gpu-allocation-{time.time_ns()}.json", info)
    children, handles = [], []
    try:
        for i in range(gpu_count):
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=ids[i])
            args = [
                sys.executable,
                "-u",
                "-m",
                "cadquery_baseline.inference.generate",
                "--checkpoint",
                config["checkpoint"],
                "--model",
                config["model"],
                "--point-weights",
                config["point_weights"],
                "--index",
                str(output / f"inputs/shard-{i}.jsonl"),
                "--output",
                str(output / f"shard-{i}"),
                "--device",
                "cuda:0",
                "--max-new-tokens",
                str(config["max_new_tokens"]),
                "--seconds-per-program",
                str(config["seconds_per_program"]),
            ]
            d = output / f"shard-{i}"
            if resume and (d / "run.json").exists():
                saved = json.loads((d / "run.json").read_text())
                if saved.get("model_load_error"):
                    raise RuntimeError(
                        "previous model load failed; fix environment and use a new output directory"
                    )
                args.append("--resume")
            elif d.exists() and any(d.iterdir()):
                raise RuntimeError(
                    f"{d} contains incomplete startup artifacts; use a new output directory"
                )
            log = (output / "logs" / f"shard-{i}-{time.time_ns()}.log").open("wb")
            handles.append(log)
            children.append(
                subprocess.Popen(
                    args,
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            )
        exits = [p.wait() for p in children]
        put(output / f"worker-exits-{time.time_ns()}.json", exits)
        return exits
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
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--prepare-only", action="store_true")
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    output = a.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".writer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        config = json.loads(a.config.read_text())
        keys = prepare(config, output)
        if a.prepare_only:
            print(
                json.dumps(
                    {
                        "prepared": len(keys),
                        "shards": config.get("gpu_count", 2),
                        "generation_started": False,
                        "evaluation_run": False,
                    }
                )
            )
            return 0
        (output / "logs").mkdir(exist_ok=True)

        def interrupted(signum, frame):
            raise KeyboardInterrupt(f"received signal {signum}")

        signal.signal(signal.SIGTERM, interrupted)
        exits = launch(config, output, a.resume)
        summary = merge(output, keys)
        print(json.dumps(summary))
        return int(
            any(exits) or any(k != "generated" for k in summary["status_counts"])
        )


if __name__ == "__main__":
    raise SystemExit(main())
