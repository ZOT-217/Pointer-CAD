"""Bounded per-record CPU evaluation, independent of every model provider."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import tempfile
import time
from . import contract as c
from . import sandbox
from .resources import resolve_resources


def protocol_summary(rows, geometry_options):
    if geometry_options.get("geometry_metric") != "voxel":
        return {}
    from collections import Counter

    paired = [
        r
        for r in rows
        if r.get("iou") is not None and r.get("zero_rotation_voxel_iou") is not None
    ]
    n = len(rows)
    return {
        "geometry_protocol": {
            **geometry_options,
            "overlapping_solids": "occupied union for scoring; original program and execution status unchanged",
            "empty_voxel_masks": "unscored; retained in all-record denominator",
            "chamfer_definition": "sum of directional mean squared distances at IoU-winning rotation; seed 0 for each surface",
        },
        "rotation_diagnostic": {
            "underresolved_records": sum(
                r.get("comparison", {}).get("metric_status") == "underresolved_voxels"
                for r in rows
            ),
            "overlap_union_records": sum(
                any(
                    v.get("overlap_union")
                    for v in r.get("comparison", {})
                    .get("geometry_preparation", {})
                    .values()
                )
                for r in rows
            ),
            "paired_records": len(paired),
            "zero_angle_iou_all_records_failure_zero": sum(
                r["zero_rotation_voxel_iou"] for r in paired
            )
            / n
            if n
            else None,
            "best_angle_iou_all_records_failure_zero": sum(r["iou"] for r in paired) / n
            if n
            else None,
            "improved_records": sum(
                r["iou"] > r["zero_rotation_voxel_iou"] + 1e-12 for r in paired
            ),
            "best_angle_counts": dict(
                Counter(str(r["best_rotation_degrees"]) for r in paired)
            ),
        },
    }


def evaluate_record(
    record,
    generated,
    root,
    options,
    normalization="none",
    cached=None,
    geometry_options=None,
):
    geometry_options = geometry_options or {}
    start = time.monotonic()
    row = {
        **c.identity(record),
        "key": list(c.key(record)),
        "schema": c.VERSION,
        "action_count": record["action_count"],
        "operation_histogram": record.get("operation_histogram", {}),
        "completed": False,
        "executed": False,
        "valid_brep": False,
        "iou": None,
        "chamfer_squared": None,
        "chamfer_squared_normalized": None,
        "failure_stage": None,
        "failure_reason": None,
        "usage": {},
        "cost_usd": None,
        "generation_seconds": None,
        "execution_seconds": None,
        "scoring_seconds": None,
        "normalization": normalization,
        "geometry_options": geometry_options,
    }
    directory = root / c.slug(record)
    directory.mkdir()
    try:
        if generated is None:
            row.update(failure_stage="generation", failure_reason="missing generation")
            return row
        for name in (
            "completed",
            "usage",
            "cost_usd",
            "generation_seconds",
            "requested_model",
            "reported_model",
            "provider",
        ):
            row[name] = generated.get(name)
        row["generation"] = generated
        if not generated.get("program_path") or generated.get("status") in (
            "generation_error",
            "model_load_error",
            "out_of_context",
        ):
            row.update(
                failure_stage="generation",
                failure_reason=generated.get("failure_reason") or "no program",
            )
            return row
        row["failure_stage"] = "execution"
        if cached is None:
            result = sandbox.run(
                {"program.py": generated["program_path"]},
                ["--program", "/input/program.py"],
                directory / "execution",
                **options,
            )
            pred_step = directory / "execution/result.step"
        else:
            old, old_directory = cached
            if old.get("generation") != generated:
                raise ValueError("Cached execution generation receipt differs")
            result = old["execution"]
            pred_step = old_directory / "execution/result.step"
            row["execution_reused_from"] = str(old_directory)
        row["execution"] = result
        row["execution_seconds"] = result["seconds"]
        row["executed"] = bool(result.get("executed"))
        row["valid_brep"] = bool(result.get("valid_brep"))
        if not row["valid_brep"]:
            row["failure_stage"] = (
                "execution" if not row["executed"] else "brep_validation"
            )
            row["failure_reason"] = (
                result.get("error")
                or result.get("failure_reason")
                or "no valid positive-volume solid"
            )
            return row
        row["failure_stage"] = "reference"
        data, info = c.reference(record)
        row["reference"] = info
        # Target STEP becomes visible only to the comparison process, never the generated-code worker.
        with tempfile.TemporaryDirectory(prefix="cad-reference-") as temp:
            ref = Path(temp) / "reference.step"
            ref.write_bytes(data)
            row["failure_stage"] = "geometry"
            result = sandbox.run(
                {"pred.step": pred_step, "reference.step": ref},
                [
                    "--pred-step",
                    "/input/pred.step",
                    "--reference-step",
                    "/input/reference.step",
                    "--normalization",
                    normalization,
                    *[
                        item
                        for name, value in geometry_options.items()
                        for item in ("--" + name.replace("_", "-"), str(value))
                    ],
                ],
                directory / "comparison",
                **options,
            )
        row["comparison"] = result
        row["scoring_seconds"] = result["seconds"]
        for name in ("iou", "chamfer_squared", "chamfer_squared_normalized"):
            row[name] = result.get(name)
        if geometry_options.get("geometry_metric") == "voxel":
            for name in (
                "best_rotation_degrees",
                "zero_rotation_voxel_iou",
                "max_voxel_iou",
                "chamfer_distance",
            ):
                row[name] = result.get(name)
        if row["iou"] is None or row["chamfer_squared"] is None:
            row["failure_reason"] = (
                result.get("error")
                or result.get("iou_error")
                or result.get("failure_reason")
            )
        else:
            row["failure_stage"] = None
    except Exception as exc:
        row["failure_reason"] = repr(exc)
    finally:
        row["evaluation_seconds"] = time.monotonic() - start
        c.save(directory / "record.json", row)
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--index", type=Path, required=True)
    ap.add_argument("--generations", type=Path, nargs="+", required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument(
        "--workers",
        type=int,
        help="Default: CPU/memory budget divided by per-worker resources",
    )
    ap.add_argument("--occ-threads", type=int, default=1)
    ap.add_argument(
        "--cpu-budget",
        type=int,
        help="Optional CPU cap within detected affinity/cgroup allocation",
    )
    ap.add_argument("--timeout", type=float, default=60)
    ap.add_argument("--cpu-seconds", type=int, default=45)
    ap.add_argument("--memory-gb", type=int, default=6)
    ap.add_argument("--cad-python", default=sandbox.CAD_PYTHON)
    ap.add_argument(
        "--normalization",
        choices=["none", "bbox-longest", "bbox-diagonal", "radial"],
        default="none",
        help="Center/scale geometry; radial normalization supports rotation search",
    )
    ap.add_argument(
        "--reuse-execution-from",
        type=Path,
        help="Completed evaluation of identical cohort/receipts; reuse its execution results and STEP",
    )
    ap.add_argument("--geometry-metric", choices=["solid", "voxel"], default="solid")
    ap.add_argument("--rotation-step-degrees", type=int, default=45)
    ap.add_argument("--voxel-resolution", type=int, default=64)
    ap.add_argument("--chamfer-points", type=int, default=10000)
    ap.add_argument("--tessellation-tolerance", type=float, default=1.0)
    args = ap.parse_args()
    if (args.geometry_metric == "voxel") != (args.normalization == "radial"):
        ap.error(
            "Voxel rotation search requires radial normalization; solid metrics use none/bbox normalization"
        )
    if (
        args.rotation_step_degrees <= 0
        or 360 % args.rotation_step_degrees
        or args.voxel_resolution < 2
        or args.chamfer_points < 1
        or args.tessellation_tolerance <= 0
    ):
        ap.error("Invalid voxel geometry settings")
    geometry_options = (
        {
            name: getattr(args, name)
            for name in (
                "geometry_metric",
                "rotation_step_degrees",
                "voxel_resolution",
                "chamfer_points",
                "tessellation_tolerance",
            )
        }
        if args.geometry_metric == "voxel"
        else {}
    )
    if min(args.timeout, args.cpu_seconds, args.memory_gb) <= 0:
        ap.error("resource limits must be positive")
    try:
        resources = resolve_resources(
            args.workers, args.occ_threads, args.cpu_budget, args.memory_gb
        )
    except ValueError as exc:
        ap.error(str(exc))
    args.workers = resources["workers"]
    root = args.output.resolve()
    with c.run_lock(root):
        if (root / "settings.json").exists():
            ap.error(
                "evaluation outputs must be new; the same generations can be evaluated to another directory"
            )
        cohort = c.records(args.index)
        if any(not row.get("complete_history") for row in cohort):
            raise ValueError("Expected a complete record")
        predictions = c.load_generations(args.generations, cohort)
        cached = {}
        if args.reuse_execution_from:
            previous = args.reuse_execution_from.resolve()
            settings = json.loads((previous / "settings.json").read_text())
            summary = json.loads((previous / "summary.json").read_text())
            if (
                not summary.get("complete")
                or settings["index_sha256"]
                != hashlib.sha256(args.index.read_bytes()).hexdigest()
            ):
                raise ValueError(
                    "Execution reuse requires a completed evaluation of identical index bytes"
                )
            old_rows = c.unique(c.json_rows(previous / "results.jsonl"))
            if set(old_rows) != {c.key(r) for r in cohort}:
                raise ValueError("Cached execution cohort differs")
            for record in cohort:
                k = c.key(record)
                old = old_rows[k]
                if old.get("generation") != predictions.get(k):
                    raise ValueError("Cached execution generation receipt differs")
                if "execution" in old:
                    directory = previous / c.slug(record)
                    if (
                        old.get("valid_brep")
                        and not (directory / "execution/result.step").is_file()
                    ):
                        raise ValueError("Cached valid STEP is missing")
                    cached[k] = (old, directory)
        c.save(
            root / "settings.json",
            {
                "schema": c.VERSION,
                "index": str(args.index.resolve()),
                "index_sha256": hashlib.sha256(args.index.read_bytes()).hexdigest(),
                "generations": [str(p.resolve()) for p in args.generations],
                "workers": args.workers,
                "timeout": args.timeout,
                "memory_gb": args.memory_gb,
                "cpu_seconds": args.cpu_seconds,
                "worker_sha256": hashlib.sha256(
                    sandbox.WORKER.read_bytes()
                ).hexdigest(),
                "step_scorer_sha256": hashlib.sha256(
                    (sandbox.GEOMETRY / "score.py").read_bytes()
                ).hexdigest(),
                "voxel_kernel_sha256": hashlib.sha256(
                    (sandbox.GEOMETRY / "voxel_geometry.py").read_bytes()
                ).hexdigest(),
                "geometry_checks_sha256": hashlib.sha256(
                    (sandbox.GEOMETRY / "geometry_checks.py").read_bytes()
                ).hexdigest(),
                "geometry_options": geometry_options,
                "isolation_probe": sandbox.preflight(args.cad_python),
                "resources": resources,
                "normalization": args.normalization,
                "reuse_execution_from": str(args.reuse_execution_from.resolve())
                if args.reuse_execution_from
                else None,
            },
        )
        options = {
            "python": args.cad_python,
            "timeout": args.timeout,
            "cpu_seconds": args.cpu_seconds,
            "memory_gb": args.memory_gb,
            "occ_threads": args.occ_threads,
        }
        started = time.monotonic()

        def task(r):
            return evaluate_record(
                r,
                predictions.get(c.key(r)),
                root,
                options,
                args.normalization,
                cached.get(c.key(r)),
                geometry_options,
            )

        with (
            ThreadPoolExecutor(max_workers=args.workers) as pool,
            (root / "results.jsonl").open("w") as stream,
        ):
            rows = []
            for row in pool.map(task, cohort):
                rows.append(row)
                stream.write(json.dumps(row, allow_nan=False) + "\n")
                stream.flush()
                print(
                    json.dumps(
                        {
                            "evaluated": len(rows),
                            "total": len(cohort),
                            "key": row["key"],
                            "failure_stage": row["failure_stage"],
                            "iou": row["iou"],
                        }
                    ),
                    flush=True,
                )
                c.save(
                    root / "progress.json",
                    {
                        "evaluated_records": len(rows),
                        "cohort_records": len(cohort),
                        "complete": len(rows) == len(cohort),
                        "wall_seconds": time.monotonic() - started,
                    },
                )
        c.save(
            root / "summary.json",
            {
                **c.aggregate(rows),
                "complete": True,
                "cohort_records": len(cohort),
                "evaluated_records": len(rows),
                "resources": resources,
                "wall_seconds": time.monotonic() - started,
                "normalization": args.normalization,
                **protocol_summary(rows, geometry_options),
            },
        )


if __name__ == "__main__":
    main()
