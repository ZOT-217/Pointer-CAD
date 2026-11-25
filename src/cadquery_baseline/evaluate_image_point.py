"""Evaluate generated code only, with isolated bounded processes and explicit denominators."""

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
from .data import key, read_bytes, write_json, write_jsonl, digest
from .record_reader import iter_records, read_json

CAD_PYTHON = "/root/miniconda/envs/cadquery2crs/bin/python"


def run_worker(arguments, directory, timeout=60, python=CAD_PYTHON):
    directory.mkdir(parents=True, exist_ok=True)
    output = directory / "result.json"
    command = [
        python,
        str(Path(__file__).with_name("execute_worker.py")),
        "--output",
        str(output),
        *arguments,
    ]
    env = dict(
        os.environ,
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        PYTHONPATH="",
        PYTHONDONTWRITEBYTECODE="1",
    )
    start = time.monotonic()
    with (directory / "console.log").open("w") as log:
        proc = subprocess.Popen(
            command,
            cwd=directory,
            stdout=log,
            stderr=subprocess.STDOUT,
            env=env,
            start_new_session=True,
        )
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
            return {
                "executed": False,
                "valid_brep": False,
                "status": "timeout",
                "seconds": time.monotonic() - start,
            }
    result = (
        json.loads(output.read_text())
        if output.exists()
        else {
            "executed": False,
            "valid_brep": False,
            "error": "worker exited without result",
        }
    )
    result.update({"returncode": proc.returncode, "seconds": time.monotonic() - start})
    return result


def bucket(n):
    return (
        "01-05"
        if n <= 5
        else "06-10"
        if n <= 10
        else "11-20"
        if n <= 20
        else "21-40"
        if n <= 40
        else "41+"
    )


def summarize(rows):
    n = len(rows)
    valid = sum(bool(r.get("valid_brep")) for r in rows)
    out = {
        "records": n,
        "completed_programs": sum(bool(r.get("completed")) for r in rows),
        "executable_programs": sum(bool(r.get("executed")) for r in rows),
        "valid_breps": valid,
        "input_or_generation_errors": sum(
            r.get("status") not in ("generated", None) for r in rows
        ),
        "reference_locator_present": sum(
            bool(r.get("reference_locator_present")) for r in rows
        ),
        "reference_geometry_available": sum(
            bool(r.get("reference_available")) for r in rows
        ),
    }
    for field in ["iou", "chamfer_squared", "chamfer_squared_normalized"]:
        values = [r[field] for r in rows if r.get(field) is not None]
        out[field] = {
            "scored": len(values),
            "unscored": n - len(values),
            "denominator_records": n,
            "coverage": len(values) / n if n else None,
            "mean_on_scored": sum(values) / len(values) if values else None,
        }
    out["completion_rate"] = out["completed_programs"] / n if n else None
    out["execution_success_rate"] = out["executable_programs"] / n if n else None
    out["valid_positive_volume_solid_rate"] = valid / n if n else None
    # Supplemental unconditional IoU; preserve baseline conditional geometry means.
    out["iou"]["mean_all_records_unscored_zero"] = (
        sum(r.get("iou") or 0 for r in rows) / n if n else None
    )
    # Missing geometry metrics remain null; failures are explicit, never removed from denominators.
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", type=Path, required=True)
    ap.add_argument("--generations", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--cad-python", default=CAD_PYTHON)
    ap.add_argument("--timeout", type=int, default=60)
    ap.add_argument(
        "--keys-json",
        type=Path,
        help="Explicit selected cohort, e.g. generation selected_keys.json",
    )
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        raise ValueError("Evaluation output directory must be empty")
    records = {key(r): r for r in iter_records(args.index)}
    if args.keys_json:
        selected = json.loads(args.keys_json.read_text())
        wanted = {tuple(k) for k in selected}
        if not wanted or len(wanted) != len(selected) or not wanted <= records.keys():
            raise ValueError("Empty, duplicate or unknown evaluation keys")
        records = {k: r for k, r in records.items() if k in wanted}
    prediction_rows = list(map(json.loads, args.generations.read_text().splitlines()))
    predictions = {tuple(r["key"]): r for r in prediction_rows}
    if len(predictions) != len(prediction_rows):
        raise ValueError("Duplicate generated record")
    if not predictions.keys() <= records.keys():
        raise ValueError("Unknown generated record")
    rows = []
    for i, (k, r) in enumerate(records.items()):
        generated = predictions.get(
            k, {"key": k, "status": "missing_generation", "completed": False}
        )
        entry = {
            **generated,
            "source": r["source"],
            "action_count": r["action_count"],
            "gt_construction_length_bin": bucket(r["action_count"]),
        }
        directory = args.output / f"{i:05d}"
        if generated.get("program_path") and generated.get("status") == "generated":
            try:
                result = run_worker(
                    ["--program", str(Path(generated["program_path"]).resolve())],
                    directory,
                    args.timeout,
                    args.cad_python,
                )
            except Exception as exc:
                result = {
                    "executed": False,
                    "valid_brep": False,
                    "status": "worker_error",
                    "error": repr(exc),
                }
            if "status" in result:
                result["execution_status"] = result.pop("status")
            entry.update(result)
        ref = r["assets"].get("reference_step")
        entry["reference_kind"] = (
            "original_reference_step" if ref else "certified_final_execution_step"
        )
        if not ref:
            ref = r["assets"].get("native_v2", {}).get("current-execution.step")
        entry["reference_locator_present"] = bool(ref)
        entry["reference_available"] = False
        if entry.get("valid_brep") and ref:
            try:
                data = read_bytes(ref)
                if entry["reference_kind"] == "certified_final_execution_step":
                    certificate = read_json(
                        r["assets"]["native_v2"]["geometry_certificate.json"]
                    )
                    if certificate.get("status") != "PASS" or certificate.get(
                        "current_execution_step_sha256"
                    ) != digest(data):
                        raise ValueError(
                            "Final execution STEP is not covered by a passing geometry certificate"
                        )
                    entry["reference_certificate"] = {
                        "status": certificate["status"],
                        "step_sha256": digest(data),
                        "metrics": certificate.get("metrics"),
                    }
                ref_path = directory / "reference.step"
                ref_path.write_bytes(data)
                entry["reference_available"] = True
                score = run_worker(
                    [
                        "--pred-step",
                        str((directory / "result.step").resolve()),
                        "--reference-step",
                        str(ref_path.resolve()),
                    ],
                    directory / "comparison",
                    args.timeout,
                    args.cad_python,
                )
                if "status" in score:
                    score["geometry_status"] = score.pop("status")
                # Execution fields describe generated program, not comparison subprocess.
                entry.update(
                    {
                        k: v
                        for k, v in score.items()
                        if k not in ("executed", "valid_brep", "returncode", "seconds")
                    }
                )
            except Exception as e:
                entry["geometry_error"] = repr(e)
        rows.append(entry)
        print(json.dumps(entry), flush=True)
        write_jsonl(args.output / "results.jsonl", rows)
    by_source = {
        s: summarize([r for r in rows if r["source"] == s])
        for s in sorted({r["source"] for r in rows})
    }
    by_length = {
        s: summarize([r for r in rows if r["gt_construction_length_bin"] == s])
        for s in sorted({r["gt_construction_length_bin"] for r in rows})
    }
    write_json(
        args.output / "summary.json",
        {
            "overall": summarize(rows),
            "by_source": by_source,
            "by_gt_action_count": by_length,
            "cohort": str(args.index),
            "selected_keys": str(args.keys_json) if args.keys_json else None,
            "protocol": "EOS completion; execution of generated code; valid positive-volume solid B-Rep; same-frame STEP IoU; symmetric sampled mean-squared Chamfer",
            "comparison_cohort": "All index records retained in denominators; metric availability counts explicit",
            "note": "action_count includes Sketch and CRS operations; this is the shared construction-length proxy, not Python line count",
        },
    )


if __name__ == "__main__":
    main()
