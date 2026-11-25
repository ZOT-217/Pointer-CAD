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
from pcad_extended import CONTRACT, VERSION
from cadquery2crs.dataset import FORMAT as SAMPLE_FORMAT


SPLITS = ("train", "val", "test")


def membership_key(row):
    return row["source"], row["record_key"]


def member_splits(rows):
    members = {}
    for row in rows:
        key = membership_key(row)
        split = row["split"]
        if split not in SPLITS:
            raise ValueError(f"invalid_split:{key}:{split}")
        if key in members:
            raise ValueError(f"duplicate_source_membership:{key}")
        members[key] = split
    return members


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


def upstream_receipt(manifest):
    if manifest.name != "records.jsonl":
        raise ValueError(f"upstream_records_manifest_required:{manifest}")
    receipt = manifest.with_name("complete.json")
    if not receipt.is_file():
        raise ValueError(f"upstream_unit_incomplete:{manifest.parent}")
    data = json.loads(receipt.read_text())
    counts = data.get("counts", {})
    prepared, failed = (counts.get(key, 0) for key in ("prepared", "failed"))
    if (
        data.get("format") != SAMPLE_FORMAT
        or not all(type(n) is int and n >= 0 for n in (prepared, failed))
        or data.get("records") != prepared + failed
    ):
        raise ValueError(f"invalid_upstream_receipt:{receipt}")
    return prepared


def prepared_rows(manifest):
    expected = upstream_receipt(manifest)
    rows = []
    with manifest.open("rb") as stream:
        while line := stream.readline():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("format") != SAMPLE_FORMAT or row.get("status") != "prepared":
                raise ValueError("prepared_crs_sample_required")
            rows.append(
                (
                    row,
                    {
                        "path": str(manifest),
                        "offset": stream.tell() - len(line),
                        "size": len(line),
                    },
                )
            )
    if len(rows) != expected:
        raise ValueError(f"upstream_unit_count_mismatch:{manifest}")
    return rows


def prepare(upstream_units, output, shards):
    if shards < 1:
        raise ValueError("positive_shard_count_required")
    units = [unit.resolve() for unit in upstream_units]
    if not units or len(set(units)) != len(units):
        raise ValueError("unique_upstream_units_required")
    rows = []
    counts = {split: {"records": 0, "actions": 0} for split in SPLITS}
    for unit in units:
        for row, locator in prepared_rows(unit / "records.jsonl"):
            rows.append(
                {
                    **{
                        k: row[k]
                        for k in ("source", "record_key", "split", "action_count")
                    },
                    "source_index": locator,
                }
            )
    member_splits(rows)
    for row in rows:
        counter = counts[row["split"]]
        counter["records"] += 1
        counter["actions"] += row["action_count"]
    output.mkdir(parents=True, exist_ok=False)
    buckets = [[] for _ in range(shards)]
    loads = [0] * shards
    for row in sorted(rows, key=lambda r: (-r["action_count"], membership_key(r))):
        i = min(range(shards), key=lambda i: (loads[i], i))
        buckets[i].append(row)
        loads[i] += row["action_count"]
    for i, bucket in enumerate(buckets):
        with (output / f"shard-{i:03d}.jsonl").open("x") as f:
            for j, row in enumerate(
                sorted(bucket, key=lambda r: (r["split"], membership_key(r)))
            ):
                f.write(json.dumps({**row, "output_record": f"records/{j:06d}"}) + "\n")
    dump(
        output / "manifest.json",
        dict(
            format=VERSION,
            upstream_units=[str(unit) for unit in units],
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
            line = source.read(locator["size"])
        if len(line) != locator["size"]:
            raise ValueError("source_index_row_truncated")
        original = json.loads(line)
        if membership_key(original) != membership_key(row):
            raise ValueError("source_index_identity_changed")
        if original["split"] != row["split"]:
            raise ValueError("source_index_split_changed")
        row = {**original, "output_record": row["output_record"]}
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
    workspace = Path(
        os.environ.get("CAD_MLLM_WORKSPACE", "/mnt/afs/L202500475")
    ).resolve()
    afs = Path("/mnt/afs")
    if (
        workspace == afs
        or not workspace.is_relative_to(afs)
        or not output.resolve().is_relative_to(workspace)
    ):
        raise ValueError("outputs_must_be_in_execution_afs_workspace")
    manifest = manifest.resolve()
    if manifest.name == "records.jsonl":
        rows = [row for row, _ in prepared_rows(manifest)]
    else:
        # A planned shard can reference several completed upstream units.
        rows = [
            json.loads(line)
            for line in manifest.read_text().splitlines()
            if line.strip()
        ]
        for path in {row["source_index"]["path"] for row in rows}:
            upstream_receipt(Path(path))
    member_splits(rows)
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


def write_training_indexes(output, retained, conditioning):
    """Write an explicit training cohort using the configured conditioning locators."""
    indexes = output / "training-ready"
    indexes.mkdir()
    required = (
        ("rgb", "pointcloud_surface") if conditioning == "rgb-point" else ("rgb",)
    )
    counts = {}
    for split in SPLITS:
        rows = sorted((r for r in retained if r["split"] == split), key=membership_key)
        if any(r.get("contract") != CONTRACT for r in rows):
            raise ValueError("compiled_supervision_contract_mismatch")
        ready = [
            r for r in rows if all(r["conditioning_coverage"][k] for k in required)
        ]
        with (indexes / f"{split}_records.jsonl").open("x") as stream:
            for r in ready:
                stream.write(json.dumps(r) + "\n")
        counts[split] = dict(
            ready=len(ready),
            missing_conditioning=len(rows) - len(ready),
            construction_actions=sum(r["actions"] for r in ready),
            supervised_actions=sum(len(r["action_lengths"]) for r in ready),
        )
    return dict(contract=CONTRACT, conditioning=conditioning, counts=counts)


def merge(manifests, shard_root, output, training_conditioning=None):
    if training_conditioning not in (None, "rgb", "rgb-point"):
        raise ValueError("invalid_training_conditioning")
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
        manifest_members = member_splits(manifest_rows)
        if expected.intersection(manifest_members):
            raise ValueError("duplicate_merged_membership")
        expected.update(manifest_members)
        with (folder / "records.jsonl").open() as stream:
            entries = [json.loads(l) for l in stream]
        if member_splits(entries) != manifest_members:
            raise ValueError("shard_membership_mismatch")
        for entry in entries:
            for key in ("path", "crs_path", "native_path"):
                if entry.get(key):
                    entry[key] = str((folder / entry[key]).resolve())
            rows.append(entry)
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
    training = (
        write_training_indexes(output, retained, training_conditioning)
        if training_conditioning
        else None
    )
    if training is not None:
        report["training"] = training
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
            **({"training": training} if training else {}),
        },
    )
    return report


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="command", required=True)
    a = sub.add_parser("prepare")
    a.add_argument(
        "--upstream-unit",
        dest="upstream_units",
        type=Path,
        action="append",
        required=True,
    )
    a.add_argument("--output", type=Path, required=True)
    a.add_argument("--shards", type=int, default=8)
    a = sub.add_parser("produce")
    a.add_argument("--manifest", type=Path, required=True)
    a.add_argument("--output", type=Path, required=True)
    a.add_argument("--workers", type=int, default=64)
    a = sub.add_parser("merge")
    a.add_argument("--manifests", type=Path, required=True)
    a.add_argument("--shard-root", type=Path, required=True)
    a.add_argument("--training-conditioning", choices=("rgb", "rgb-point"))
    a.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    args = vars(a)
    command = args.pop("command")
    print(json.dumps(globals()[command](**args)), flush=True)


if __name__ == "__main__":
    main()
