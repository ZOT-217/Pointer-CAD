"""Build PCAD supervision from prepared upstream CRS sample manifests."""

import argparse
import json
import os
import time
from pathlib import Path
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pcad_extended.producer import compile_record
from pcad_extended.production_native import dump
from pcad_extended import VERSION
from cadquery2crs.dataset import FORMAT as SAMPLE_FORMAT


def cpu_workers(requested):
    count = min(64, requested, len(os.sched_getaffinity(0)))
    limit = Path("/sys/fs/cgroup/cpu.max")
    if limit.exists():
        quota, period = limit.read_text().split()
        if quota != "max":
            count = min(count, max(1, int(quota) // int(period)))
    else:
        q = Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us")
        p = Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us")
        if q.exists() and int(q.read_text()) > 0:
            count = min(count, max(1, int(q.read_text()) // int(p.read_text())))
    if count < 1:
        raise ValueError("positive_worker_count_required")
    return count


def prepare(indexes, output, shards):
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    counts = {}
    for split in ("train", "val", "test"):
        splitrows = []
        with (indexes / f"{split}_records.jsonl").open("rb") as source:
            while True:
                offset = source.tell()
                line = source.readline()
                if not line:
                    break
                if not line.strip():
                    continue
                r = json.loads(line)
                if r.get("format") != SAMPLE_FORMAT or r.get("status") != "prepared":
                    raise ValueError("prepared_crs_sample_required")
                splitrows.append(
                    {k: r[k] for k in ("record_key", "source", "action_count")}
                )
                splitrows[-1]["source_index"] = {
                    "path": str((indexes / f"{split}_records.jsonl").resolve()),
                    "offset": offset,
                    "size": len(line),
                }
        counts[split] = {
            "records": len(splitrows),
            "actions": sum(r["action_count"] for r in splitrows),
        }
        for r in splitrows:
            r["split"] = split
        rows.extend(splitrows)
    if len({r["record_key"] for r in rows}) != len(rows):
        raise ValueError("duplicate_source_membership")
    buckets = [[] for _ in range(shards)]
    loads = [0] * shards
    for row in sorted(rows, key=lambda r: (-r["action_count"], r["record_key"])):
        i = min(range(shards), key=lambda i: (loads[i], i))
        buckets[i].append(row)
        loads[i] += row["action_count"]
    for i, bucket in enumerate(buckets):
        with (output / f"shard-{i:03d}.jsonl").open("x") as f:
            for j, row in enumerate(
                sorted(bucket, key=lambda r: (r["split"], r["record_key"]))
            ):
                f.write(json.dumps({**row, "output_record": f"records/{j:06d}"}) + "\n")
    dump(
        output / "manifest.json",
        dict(
            format=VERSION,
            source_indexes=str(indexes),
            counts=counts,
            shards=[
                dict(
                    shard=i,
                    manifest=f"shard-{i:03d}.jsonl",
                    records=len(buckets[i]),
                    actions=loads[i],
                )
                for i in range(shards)
            ],
        ),
    )
    return {"counts": counts, "shard_actions": loads}


def worker(job):
    row, root = job
    if "source_index" in row:
        locator = row["source_index"]
        with open(locator["path"], "rb") as source:
            source.seek(locator["offset"])
            original = json.loads(source.read(locator["size"]))
        if original["record_key"] != row["record_key"]:
            raise ValueError("source_index_identity_changed")
        row = {**original, **row}
    destination = Path(root) / row["output_record"]
    try:
        result = compile_record(row, destination)
    except OSError:
        # Infrastructure failures must leave the unit incomplete, not filtered.
        raise
    except Exception as exc:
        result = {
            k: row[k]
            for k in (
                "record_key",
                "source",
                "split",
                "action_count",
                "operation_histogram",
            )
        }
        result.update(status="filtered", reason=f"{type(exc).__name__}:{exc}")
        stage_file = destination / "stages.json"
        result["stages"] = (
            json.loads(stage_file.read_text())
            if stage_file.exists()
            else {"stage": "input"}
        )
        destination.mkdir(parents=True, exist_ok=True)
        dump(destination / "filter.json", result)
    result["path"] = (
        row["output_record"] + "/supervision.json"
        if result["status"] == "retained"
        else None
    )
    result["crs_path"] = (
        row["output_record"] + "/pruned-crs.json"
        if result.get("stages", {}).get("pruned_json")
        else None
    )
    result["native_path"] = (
        row["output_record"] + "/native"
        if result.get("stages", {}).get("native")
        else None
    )
    return result


def produce(manifest, output, workers):
    resolved = output.resolve()
    if not resolved.is_relative_to(Path("/mnt/afs/L202500475")):
        raise ValueError("outputs_must_be_primary_afs")
    rows = [json.loads(l) for l in manifest.open() if l.strip()]
    output.mkdir(parents=True, exist_ok=False)
    workers = cpu_workers(workers)
    started = time.monotonic()
    counts = Counter()
    dump(
        output / "run.json",
        dict(
            format=VERSION,
            manifest=str(manifest.resolve()),
            records=len(rows),
            workers=workers,
        ),
    )
    with (
        ProcessPoolExecutor(max_workers=workers) as pool,
        (output / "records.jsonl").open("x") as index,
    ):
        jobs = [pool.submit(worker, (r, str(output))) for r in rows]
        for job in as_completed(jobs):
            result = job.result()
            index.write(json.dumps(result) + "\n")
            index.flush()
            counts[result["status"]] += 1
            print(
                json.dumps(
                    {
                        "completed": sum(counts.values()),
                        "counts": dict(counts),
                        "record_key": result["record_key"],
                        "reason": result.get("reason"),
                    }
                ),
                flush=True,
            )
    report = dict(
        format=VERSION,
        manifest=str(manifest.resolve()),
        records=len(rows),
        workers=workers,
        counts=dict(counts),
        seconds=time.monotonic() - started,
    )
    dump(output / "complete.json", report)
    return report


def merge(manifests, shard_root, output):
    plan = json.loads((manifests / "manifest.json").read_text())
    rows = []
    expected = set()
    seconds = 0.0
    for shard in plan["shards"]:
        folder = shard_root / f"{shard['shard']:03d}"
        complete = json.loads((folder / "complete.json").read_text())
        seconds += complete["seconds"]
        with (manifests / shard["manifest"]).open() as stream:
            manifest_rows = [json.loads(l) for l in stream]
        manifest_keys = {r["record_key"] for r in manifest_rows}
        expected.update(manifest_keys)
        with (folder / "records.jsonl").open() as stream:
            entries = [json.loads(l) for l in stream]
        if (
            len(entries) != len(manifest_rows)
            or {r["record_key"] for r in entries} != manifest_keys
        ):
            raise ValueError("shard_membership_mismatch")
        for entry in entries:
            for key in ("path", "crs_path", "native_path"):
                if entry.get(key):
                    entry[key] = str((folder / entry[key]).resolve())
            rows.append(entry)
    if len(rows) != len(expected):
        raise ValueError("duplicate_merged_membership")
    output.mkdir(parents=True, exist_ok=False)
    retained = [r for r in rows if r["status"] == "retained"]
    filtered = [r for r in rows if r["status"] == "filtered"]
    counts = {}
    sources = defaultdict(Counter)
    operations = defaultdict(Counter)
    for r in rows:
        sources[r["source"]][r["status"]] += 1
        for op, count in r["operation_histogram"].items():
            operations[op][r["status"]] += count
    for r in retained:
        for op, count in r["source_operation_histogram"].items():
            operations[op]["pruned"] += count - r["operation_histogram"].get(op, 0)
    for split in ("train", "val", "test"):
        selected = sorted(
            (r for r in retained if r["split"] == split), key=lambda r: r["record_key"]
        )
        (output / f"{split}_records.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in selected)
        )
        counts[split] = dict(
            records=len(selected), actions=sum(r["actions"] for r in selected)
        )
    lengths = sorted(n for r in retained for n in r["action_lengths"])
    distribution = {
        str(q): lengths[min(len(lengths) - 1, int((len(lengths) - 1) * q))]
        if lengths
        else 0
        for q in (0, 0.5, 0.9, 0.95, 0.99, 1)
    }
    report = dict(
        format=VERSION,
        input=plan["counts"],
        retained=counts,
        retention_by_source=dict(sources),
        retention_by_operation=dict(operations),
        filtering_reasons=dict(Counter(r["reason"] for r in filtered)),
        action_token_quantiles=distribution,
        max_candidate_bank=max((r["max_candidate_bank"] for r in retained), default=0),
        native_blocks_transformed=sum(r["native_blocks_transformed"] for r in retained),
        native_terminal_sampled=sum(r["native_terminal_sampled"] for r in retained),
        native_seconds=sum(r["native_seconds"] for r in retained),
        summed_shard_wall_seconds=seconds,
        records_per_summed_shard_second=len(rows) / seconds if seconds else 0,
    )
    report["pruned_actions"] = sum(r["pruned_actions"] for r in retained)
    report["stages"] = {
        stage: sum(bool(r.get("stages", {}).get(stage)) for r in rows)
        for stage in ("pruned_json", "native", "supervision")
    }
    report["stage_filters"] = {
        stage: dict(
            Counter(
                r["reason"]
                for r in filtered
                if r.get("stages", {}).get("stage") == stage
            )
        )
        for stage in ("input", "admission", "native", "supervision")
    }
    report["multi_result"] = {
        stage: sum(
            bool(r.get("stages", {}).get(stage))
            and r.get("stages", {}).get("result_bodies", 0) > 1
            for r in rows
        )
        for stage in ("pruned_json", "native", "supervision")
    }
    report["native_blocks_sampled"] = sum(
        r.get("stages", {}).get("native_blocks", 0) for r in rows
    )
    for stage, key in (("pruned_json", "crs_path"), ("native", "native_path")):
        for split in ("train", "val", "test"):
            selected = sorted(
                (r for r in rows if r["split"] == split and r.get(key)),
                key=lambda r: r["record_key"],
            )
            (output / f"{split}_{stage}.jsonl").write_text(
                "".join(json.dumps(r) + "\n" for r in selected)
            )
    record_lengths = sorted(r["tokens"] for r in retained)
    report["record_token_quantiles"] = {
        str(q): record_lengths[
            min(len(record_lengths) - 1, int((len(record_lengths) - 1) * q))
        ]
        if record_lengths
        else 0
        for q in (0, 0.5, 0.9, 0.95, 0.99, 1)
    }
    report["native_seconds"] = sum(
        r.get("stages", {}).get("native_seconds", 0) for r in rows
    )
    report["native_blocks_per_worker_second"] = (
        report["native_blocks_sampled"] / report["native_seconds"]
        if report["native_seconds"]
        else 0
    )
    dump(output / "report.json", report)
    (output / "filtered.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in filtered)
    )
    dump(
        output / "complete.json",
        {
            "format": VERSION,
            "records": len(rows),
            "retained": len(retained),
            "shards": len(plan["shards"]),
        },
    )
    return report


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="command", required=True)
    a = sub.add_parser("prepare")
    a.add_argument("--indexes", type=Path, required=True)
    a.add_argument("--output", type=Path, required=True)
    a.add_argument("--shards", type=int, default=8)
    a = sub.add_parser("produce")
    a.add_argument("--manifest", type=Path, required=True)
    a.add_argument("--output", type=Path, required=True)
    a.add_argument("--workers", type=int, default=64)
    a = sub.add_parser("merge")
    a.add_argument("--manifests", type=Path, required=True)
    a.add_argument("--shard-root", type=Path, required=True)
    a.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    args = vars(a)
    command = args.pop("command")
    print(json.dumps(globals()[command](**args)), flush=True)


if __name__ == "__main__":
    main()
