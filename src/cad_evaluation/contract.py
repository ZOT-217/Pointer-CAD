"""Identity, compatibility and aggregation shared by Exp3 and external generation."""

import contextlib
import fcntl
import hashlib
import json
import math
from pathlib import Path
from cad_mllm_assets import read_bytes, read_json
from cadquery_baseline.data.records import iter_records

VERSION = "cad-oneshot-eval-v1"
ADVANCED = (
    "RevolveFeature",
    "FilletFeature",
    "ChamferFeature",
    "LoftFeature",
    "SweepFeature",
)
BINS = ("01-05", "06-10", "11-20", "21-40", "41+")


def key(row):
    value = row.get("key")
    if value is None:
        value = [row[k] for k in ("source", "record_key", "variant_id")]
    if len(value) != 3 or not all(isinstance(x, str) and x for x in value):
        raise ValueError("identity requires source/record_key/variant_id strings")
    for name, part in zip(("source", "record_key", "variant_id"), value):
        if name in row and row[name] != part:
            raise ValueError("conflicting key and identity field: " + name)
    return tuple(value)


def identity(row):
    return dict(zip(("source", "record_key", "variant_id"), key(row)))


def slug(row):
    return hashlib.sha256(json.dumps(key(row), ensure_ascii=False).encode()).hexdigest()


def partition(row, count):
    return int(slug(row), 16) % count


def json_rows(path):
    return [
        json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()
    ]


def unique(rows):
    out = {}
    for row in rows:
        k = key(row)
        if k in out:
            raise ValueError(f"duplicate record: {k}")
        out[k] = row
    return out


def records(path):
    rows = list(iter_records(path))
    unique(rows)
    return rows


def save(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )
    tmp.replace(path)


def save_rows(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        "".join(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n" for r in rows)
    )
    tmp.replace(path)


@contextlib.contextmanager
def run_lock(directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".lock").open("a") as file:
        fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def bind_run(directory, settings):
    path = Path(directory) / "settings.json"
    if path.exists() and json.loads(path.read_text()) != settings:
        raise ValueError("resume settings differ; use a new output directory")
    save(path, settings)


def reference(record):
    """Exp3 fa75124 certificate rules, no geometry regeneration."""
    original = record["assets"].get("reference_step")
    ref = original or record["assets"].get("native_v2", {}).get(
        "current-execution.step"
    )
    if not ref:
        raise ValueError("missing reference STEP")
    data = read_bytes(ref)
    sha = hashlib.sha256(data).hexdigest()
    info = {
        "kind": "original_reference_step"
        if original
        else "certified_final_execution_step",
        "sha256": sha,
        "locator": ref,
    }
    if not original:
        cert = read_json(record["assets"]["native_v2"]["geometry_certificate.json"])
        if (
            cert.get("status") != "PASS"
            or cert.get("current_execution_step_sha256") != sha
        ):
            raise ValueError(
                "Final execution STEP is not covered by a passing geometry certificate"
            )
        info["certificate"] = {
            "status": "PASS",
            "step_sha256": sha,
            "metrics": cert.get("metrics"),
        }
    return data, info


def generation(row, index_by_sample=None, base=None):
    """Read canonical, Exp3 generations.jsonl or Exp4 results.jsonl without a model call."""
    if not row.get("key") and not all(
        k in row for k in ("source", "record_key", "variant_id")
    ):
        if not index_by_sample or row.get("sample_id") not in index_by_sample:
            raise ValueError("legacy Exp4 sample_id does not match the supplied index")
        row = {**row, **identity(index_by_sample[row["sample_id"]])}
    usage = row.get("usage") or {}
    if not usage and ("prompt_tokens" in row or "generated_tokens" in row):
        usage = {
            "input_tokens": row.get("prompt_tokens", 0),
            "output_tokens": row.get("generated_tokens", 0),
        }
    program = row.get("program_path") or row.get("artifact_paths", {}).get("program")
    if program and base and not Path(program).is_absolute():
        program = str((base / program).resolve())
    return {
        **row,
        "schema": VERSION,
        **identity(row),
        "key": list(key(row)),
        "completed": bool(row.get("completed", row.get("program_completion", False))),
        "program_path": program,
        "usage": usage,
        "generation_seconds": row.get(
            "generation_seconds", row.get("seconds", row.get("wall_time_seconds"))
        ),
        "requested_model": row.get("requested_model", row.get("model")),
        "reported_model": row.get("reported_model"),
        "cost_usd": row.get("cost_usd"),
        "failure_reason": row.get("failure_reason", row.get("error")),
    }


def load_generations(paths, cohort):
    mapping = {":".join(key(r)): r for r in cohort}
    if len(mapping) != len(cohort):
        raise ValueError("ambiguous legacy sample_id; use explicit key triples")
    out = []
    for path in paths:
        out += [
            generation(r, mapping, Path(path).resolve().parent) for r in json_rows(path)
        ]
    predictions = unique(out)
    if not predictions.keys() <= unique(cohort).keys():
        raise ValueError("generations contain identities outside the cohort")
    return predictions


def bucket(n):
    return (
        BINS[0]
        if n <= 5
        else BINS[1]
        if n <= 10
        else BINS[2]
        if n <= 20
        else BINS[3]
        if n <= 40
        else BINS[4]
    )


def summary(rows):
    n = len(rows)
    out = {"records": n}
    for field in ("completed", "executed", "valid_brep"):
        count = sum(bool(r.get(field)) for r in rows)
        out[field] = {"count": count, "rate_all_records": count / n if n else None}
    for field in (
        "iou",
        "chamfer_squared",
        "chamfer_squared_normalized",
        "generation_seconds",
        "execution_seconds",
        "scoring_seconds",
        "evaluation_seconds",
        "cost_usd",
    ):
        vals = [
            r[field]
            for r in rows
            if isinstance(r.get(field), (int, float)) and math.isfinite(r[field])
        ]
        out[field] = {
            "available": len(vals),
            "coverage": len(vals) / n if n else None,
            "mean_available": sum(vals) / len(vals) if vals else None,
        }
        if field == "iou":
            out[field]["mean_all_records_failure_zero"] = sum(vals) / n if n else None
        if field == "cost_usd":
            out[field]["total_known_usd"] = sum(vals) if vals else None
    for token in ("input_tokens", "output_tokens"):
        vals = [
            r["usage"][token] for r in rows if r.get("usage", {}).get(token) is not None
        ]
        out[token] = {
            "available": len(vals),
            "total_known": sum(vals) if vals else None,
            "mean_available": sum(vals) / len(vals) if vals else None,
        }
    return out


def aggregate(rows):
    by_source = {
        s: summary([r for r in rows if r["source"] == s])
        for s in sorted({r["source"] for r in rows})
    }
    macro = {}
    for field, metric in [
        ("completed", "rate_all_records"),
        ("executed", "rate_all_records"),
        ("valid_brep", "rate_all_records"),
        ("iou", "mean_all_records_failure_zero"),
        ("chamfer_squared", "mean_available"),
        ("chamfer_squared_normalized", "mean_available"),
    ]:
        vals = [
            s[field][metric] for s in by_source.values() if s[field][metric] is not None
        ]
        macro[field] = {
            "mean": sum(vals) / len(vals) if vals else None,
            "sources_available": len(vals),
            "sources_total": len(by_source),
            "statistic": metric,
        }
    for name, field, metric in [
        ("iou_scored", "iou", "mean_available"),
        ("iou_coverage", "iou", "coverage"),
        ("chamfer_coverage", "chamfer_squared", "coverage"),
        *[
            (f, f, "mean_available")
            for f in (
                "generation_seconds",
                "execution_seconds",
                "scoring_seconds",
                "evaluation_seconds",
                "cost_usd",
                "input_tokens",
                "output_tokens",
            )
        ],
    ]:
        vals = [
            s[field][metric] for s in by_source.values() if s[field][metric] is not None
        ]
        macro[name] = {
            "mean": sum(vals) / len(vals) if vals else None,
            "sources_available": len(vals),
            "sources_total": len(by_source),
            "statistic": metric,
        }
    return {
        "schema": VERSION,
        "overall": summary(rows),
        "by_source": by_source,
        "source_macro": macro,
        "by_gt_action_count": {
            b: summary([r for r in rows if bucket(r["action_count"]) == b])
            for b in BINS
        },
        "advanced_operations": {
            op: {
                str(flag).lower(): summary(
                    [
                        r
                        for r in rows
                        if bool(r.get("operation_histogram", {}).get(op, 0)) == flag
                    ]
                )
                for flag in (False, True)
            }
            for op in ADVANCED
        },
    }
