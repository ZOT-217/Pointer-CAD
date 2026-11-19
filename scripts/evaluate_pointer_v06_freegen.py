#!/usr/bin/env python3
"""Small-sample direct-coordinate STEP and CRS comparison for v0.6 runs."""

from __future__ import annotations

from collections import Counter
import argparse
import json
from pathlib import Path


def _family_sequence(path):
    document = json.loads(Path(path).read_text(encoding="utf-8"))
    features = document.get("features", {})
    sequence = document.get("sequence", ())
    return [features[row["feature"]]["type"] for row in sequence], len(
        document.get("result_bodies", ())
    )


def _edit_distance(left, right):
    previous = list(range(len(right) + 1))
    for i, left_item in enumerate(left, 1):
        current = [i]
        for j, right_item in enumerate(right, 1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[j] + 1,
                    previous[j - 1] + (left_item != right_item),
                )
            )
        previous = current
    return previous[-1]


def _shape(path):
    import cadquery as cq

    imported = cq.importers.importStep(str(path))
    if imported.size() != 1:
        raise ValueError(f"STEP import returned {imported.size()} roots")
    shape = imported.val()
    if shape is None or shape.wrapped.IsNull():
        raise ValueError("STEP import returned a null shape")
    if not shape.isValid():
        raise ValueError("STEP shape failed CadQuery validity check")
    return shape


def _iou(predicted, target):
    intersection = predicted.intersect(target)
    union = predicted.fuse(target)
    intersection_volume = abs(float(intersection.Volume()))
    union_volume = abs(float(union.Volume()))
    if union_volume <= 0:
        raise ValueError("Boolean union has zero volume")
    return intersection_volume / union_volume, intersection_volume, union_volume


def evaluate(row):
    result = {
        "sample_id": row.get("sample_id"),
        "mode": row.get("mode"),
        "gt_step_path": row.get("gt_step"),
        "generated_step_path": row.get("step_path"),
        "gt_crs_path": row.get("gt_crs"),
        "generated_crs_path": row.get("crs_path"),
        "alignment_protocol": "identity frame; no translation, rotation, scale normalization, or best-fit alignment",
        "unit_protocol": "raw CadQuery STEP coordinates in mm; B3 CRS lengths are SI metres and CadQuery applies the declared 1000 m-to-mm factor during reconstruction",
        "generated_step_valid": False,
        "iou_3d_raw_coordinate": None,
        "intersection_volume": None,
        "union_volume": None,
        "geometry_failure": None,
        "family_sequence_edit_distance": None,
        "family_sequence_edit_distance_normalized": None,
        "gt_family_sequence": None,
        "generated_family_sequence": None,
        "gt_family_counts": None,
        "generated_family_counts": None,
        "family_count_delta": None,
        "gt_body_count": None,
        "generated_body_count": None,
        "body_count_delta": None,
    }
    try:
        gt_family, gt_bodies = _family_sequence(row["gt_crs"])
        result["gt_family_sequence"] = gt_family
        result["gt_family_counts"] = dict(Counter(gt_family))
        result["gt_body_count"] = gt_bodies
    except Exception as exc:
        result["geometry_failure"] = f"ground_truth_crs/{type(exc).__name__}: {exc}"
        return result
    if not row.get("crs_path"):
        result["geometry_failure"] = "no_generated_crs"
        return result
    try:
        generated_family, generated_bodies = _family_sequence(row["crs_path"])
        result["generated_family_sequence"] = generated_family
        result["generated_family_counts"] = dict(Counter(generated_family))
        result["family_count_delta"] = {
            family: Counter(generated_family)[family] - Counter(gt_family)[family]
            for family in sorted(set(generated_family) | set(gt_family))
            if Counter(generated_family)[family] != Counter(gt_family)[family]
        }
        result["family_sequence_edit_distance"] = _edit_distance(
            generated_family, gt_family
        )
        result["family_sequence_edit_distance_normalized"] = result[
            "family_sequence_edit_distance"
        ] / max(1, len(gt_family), len(generated_family))
        result["generated_body_count"] = generated_bodies
        result["body_count_delta"] = generated_bodies - gt_bodies
        if not row.get("step_path"):
            result["geometry_failure"] = "generated_step_unavailable_for_iou"
            return result
        predicted = _shape(row["step_path"])
        result["generated_step_valid"] = True
        target = _shape(row["gt_step"])
        iou, intersection_volume, union_volume = _iou(predicted, target)
        result["iou_3d_raw_coordinate"] = max(0.0, min(1.0, iou))
        result["intersection_volume"] = intersection_volume
        result["union_volume"] = union_volume
    except Exception as exc:
        result["geometry_failure"] = f"{type(exc).__name__}: {exc}"
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = [
        json.loads(line)
        for line in args.results.read_text(encoding="utf-8").splitlines()
        if line
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(
                json.dumps(evaluate(row), sort_keys=True, allow_nan=False) + "\n"
            )
    print(
        json.dumps(
            {"results": len(rows), "output": str(args.output.resolve())}, sort_keys=True
        )
    )


if __name__ == "__main__":
    main()
