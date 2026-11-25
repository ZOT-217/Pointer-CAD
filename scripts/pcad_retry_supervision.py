"""Retry selected supervision failures using immutable, completed derived geometry.

No executor, sampler, source CRS read, or Native conversion is called. Successful
and still-filtered retry outcomes live separately; final indexes select one
outcome per baseline record without replacing any baseline artifact.
"""

import argparse
import json
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from pcad_extended.build.admission import require_active_results
from pcad_extended.build.supervision import compile_supervision
from pcad_extended.build.snapshots import dump
from cadquery2crs.pipeline.unit_runner import cpu_workers


def read(path):
    return json.loads(path.read_text())


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_lines(path, rows):
    with path.open("x") as stream:
        for row in rows:
            stream.write(json.dumps(row) + "\n")


def member_row(row, member):
    assert row["record_key"] == member["record_key"]
    # Frozen shard membership overrides source-index split aliases, as in pcad_shards.
    return {**row, "split": member["split"], "source": member["source"]}


def retry(job):
    member, output = job
    started = time.monotonic()
    original = Path(member["derived_record"])
    destination = Path(output) / member["output_record"]
    destination.mkdir(parents=True, exist_ok=False)
    prior = member["prior_outcome"]
    assert (
        prior["status"] == "filtered"
        and prior["stages"]["native"]
        and prior["stages"]["pruned_json"]
    )
    source = read(original / "pruned-crs.json")
    provenance = read(original / "provenance.json")
    assert provenance["record_key"] == member["record_key"]
    bindings = read(original / "execution-bindings.json")
    # Refer to immutable existing arrays and CRS; never write through these links.
    for name in (
        "pruned-crs.json",
        "provenance.json",
        "native",
        "reconstruction.json",
        "execution-bindings.json",
    ):
        (destination / name).symlink_to(
            (original / name).resolve(), target_is_directory=name == "native"
        )
    locator = member["source_index"]
    with open(locator["path"], "rb") as stream:
        stream.seek(locator["offset"])
        row = json.loads(stream.read(locator["size"]))
    row = member_row(row, member)
    result = dict(
        prior,
        previous_reason=prior["reason"],
        repair_group=member["repair_group"],
        reused_derived_record=str(original),
        new_native_blocks=0,
        new_native_seconds=0.0,
    )
    stage = dict(prior["stages"], stage="supervision", supervision=False)
    dump(destination / "stages.json", stage)
    try:
        if bindings["errors"]:
            raise ValueError("binding:" + bindings["errors"][0]["reason"])
        require_active_results(source)
        actions, end = compile_supervision(
            row,
            source,
            provenance["pruning"],
            bindings["selections"],
            original / "native",
            destination,
        )
        lengths = [len(a["value_ids"]) for a in [*actions, end]]
        result.pop("reason", None)
        result.update(
            status="retained",
            train_eligible=True,
            actions=len(actions),
            operation_histogram=dict(Counter(a["operation"] for a in actions)),
            source_operation_histogram=row["operation_histogram"],
            pruned_actions=provenance["pruning"]["removed_actions"],
            tokens=sum(lengths),
            action_lengths=lengths,
            max_candidate_bank=stage["max_candidate_bank"],
            native_seconds=stage["native_seconds"],
            native_blocks_transformed=0,
            native_blocks_sampled=stage["native_blocks"],
            native_terminal_sampled=len(
                source["features"][source["sequence"][-1]["feature"]].get(
                    "body_outputs", []
                )
            ),
            result_bodies=len(source["result_bodies"]),
        )
        stage.update(stage="complete", supervision=True)
    except Exception as exc:
        result.update(
            status="filtered",
            train_eligible=False,
            reason=f"{type(exc).__name__}:{exc}",
        )
    result.update(
        seconds=time.monotonic() - started,
        stages=stage,
        path=member["output_record"] + "/supervision.json"
        if result["status"] == "retained"
        else None,
        crs_path=member["output_record"] + "/pruned-crs.json",
        native_path=member["output_record"] + "/native",
    )
    stage["supervision_retry_seconds"] = result["seconds"]
    dump(destination / "stages.json", stage)
    dump(
        destination
        / ("outcome.json" if result["status"] == "retained" else "filter.json"),
        result,
    )
    return result


def run(manifest, baseline, output, workers):
    members = lines(manifest)
    base = lines(baseline / "records.jsonl")
    base_by_key = {r["record_key"]: r for r in base}
    assert len(base_by_key) == len(base)
    assert len({r["record_key"] for r in members}) == len(members)
    for m in members:
        assert m["prior_outcome"] == base_by_key[m["record_key"]]
        assert m["prior_outcome"]["status"] == "filtered"
    output.mkdir(parents=True, exist_ok=False)
    workers = cpu_workers(workers)
    started = time.monotonic()
    dump(
        output / "run.json",
        dict(
            format="pcad-extended-v1.1",
            manifest=str(manifest.resolve()),
            baseline=str(baseline.resolve()),
            records=len(members),
            workers=workers,
            mode="supervision_only",
            native_reused=True,
        ),
    )
    results = []
    counts = Counter()
    with (
        ProcessPoolExecutor(max_workers=workers) as pool,
        (output / "records.jsonl").open("x") as stream,
    ):
        jobs = [pool.submit(retry, (m, str(output))) for m in members]
        for job in as_completed(jobs):
            result = job.result()
            results.append(result)
            counts[result["status"]] += 1
            stream.write(json.dumps(result) + "\n")
            stream.flush()
            print(
                json.dumps(
                    dict(
                        completed=len(results),
                        counts=dict(counts),
                        record_key=result["record_key"],
                        reason=result.get("reason"),
                    )
                ),
                flush=True,
            )
    assert len(results) == len(members)
    return finalize(
        base, results, baseline, output, time.monotonic() - started, workers
    )


def finalize(base, results, baseline, output, seconds, workers):
    counts = Counter(r["status"] for r in results)
    replacements = {r["record_key"]: r for r in results}
    effective = []
    assert len(replacements) == len(results)
    for old in base:
        new = replacements.get(old["record_key"])
        root = output if new is not None else baseline
        row = dict(new if new is not None else old)
        for key in ("path", "crs_path", "native_path"):
            if row.get(key):
                row[key] = str((root / row[key]).absolute())
        effective.append(row)
    write_lines(output / "effective-records.jsonl", effective)
    for split in ("train", "val", "test"):
        for name, key in (
            ("records", "path"),
            ("pruned_json", "crs_path"),
            ("native", "native_path"),
        ):
            write_lines(
                output / f"{split}_{name}.jsonl",
                [r for r in effective if r["split"] == split and r.get(key)],
            )
    groups = {
        group: dict(Counter(r["status"] for r in results if r["repair_group"] == group))
        for group in sorted({r["repair_group"] for r in results})
    }
    report = dict(
        format="pcad-extended-v1.1",
        attempted=len(results),
        retry_counts=dict(counts),
        by_repair_group=groups,
        remaining_reasons=dict(
            Counter(r["reason"] for r in results if r["status"] == "filtered")
        ),
        seconds=seconds,
        workers=workers,
        new_native_blocks=0,
        new_native_seconds=0.0,
        effective=dict(
            records=len(effective),
            counts=dict(Counter(r["status"] for r in effective)),
            stages={
                s: sum(bool(r["stages"].get(s)) for r in effective)
                for s in ("pruned_json", "native", "supervision")
            },
            retained_actions=sum(
                r.get("actions", 0) for r in effective if r["status"] == "retained"
            ),
        ),
    )
    dump(output / "report.json", report)
    dump(
        output / "complete.json",
        dict(
            format="pcad-extended-v1.1",
            mode="supervision_retry",
            records=len(results),
            counts=dict(counts),
            seconds=report["seconds"],
        ),
    )
    print(json.dumps(report), flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    run(**vars(args))
