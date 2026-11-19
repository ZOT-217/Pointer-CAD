#!/usr/bin/env python3
"""Compare uninterrupted and optimizer-boundary interrupted real VLM runs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.crs_pointercad.action_order import order_digest


def compare(left, right, path="", tolerance=5e-4):
    if isinstance(left, torch.Tensor):
        if left.shape != right.shape or left.dtype != right.dtype:
            raise ValueError(f"tensor contract differs: {path}")
        if left.is_floating_point():
            delta = (
                float((left.float() - right.float()).abs().max())
                if left.numel()
                else 0.0
            )
            if delta > tolerance:
                raise ValueError(f"tensor differs by {delta}: {path}")
            return delta
        if not torch.equal(left, right):
            raise ValueError(f"discrete tensor differs: {path}")
        return 0.0
    if isinstance(left, dict):
        if set(left) != set(right):
            raise ValueError(f"mapping keys differ: {path}")
        return max(
            (
                compare(left[key], right[key], f"{path}/{key}", tolerance)
                for key in left
            ),
            default=0.0,
        )
    if isinstance(left, (tuple, list)):
        if len(left) != len(right):
            raise ValueError(f"sequence length differs: {path}")
        return max(
            (
                compare(a, b, f"{path}/{index}", tolerance)
                for index, (a, b) in enumerate(zip(left, right))
            ),
            default=0.0,
        )
    if left != right:
        raise ValueError(f"value differs: {path}")
    return 0.0


def consumed_ids(path):
    result = []
    for line in (path.parent / "metrics.jsonl").read_text().splitlines():
        row = json.loads(line)
        result.extend(row.get("action_ids_global", row.get("action_ids_rank0", ())))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--resumed", type=Path, required=True)
    parser.add_argument(
        "--resume-source",
        type=Path,
        help="step checkpoint used to start the resumed run",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    reference = torch.load(args.reference, map_location="cpu", weights_only=False)
    resumed = torch.load(args.resumed, map_location="cpu", weights_only=False)
    for key in (
        "metadata",
        "epoch",
        "cursor",
        "global_step",
        "order_hash",
        "consumed_hash",
        "scheduler",
    ):
        compare(reference[key], resumed[key], key)
    deltas = {
        key: compare(reference[key], resumed[key], key)
        for key in ("model", "optimizer", "rng_by_rank")
    }
    before, after = consumed_ids(args.reference), consumed_ids(args.resumed)
    if args.resume_source:
        source = torch.load(args.resume_source, map_location="cpu", weights_only=False)
        if (
            source["metadata"] != reference["metadata"]
            or source["cursor"] >= reference["cursor"]
        ):
            raise ValueError("resume source is not an earlier boundary of the same run")
        prefix = before[: source["cursor"]]
        if after != before[source["cursor"] :] or source[
            "consumed_hash"
        ] != order_digest([(tuple(key), action) for key, action in prefix]):
            raise ValueError("resumed action suffix or source cursor differs")
        consumed = prefix + after
    else:
        consumed = after
    if before != consumed or len({json.dumps(item) for item in consumed}) != len(
        consumed
    ):
        raise ValueError(
            "interrupted/resumed consumed action IDs differ or contain duplicates"
        )
    result = {
        "status": "PASS",
        "world_size": reference["metadata"]["world_size"],
        "manifest_sha256": reference["metadata"]["v2_manifest_sha256"],
        "split_sha256": reference["metadata"]["split_sha256"],
        "accumulation": reference["metadata"]["accumulation"],
        "workers": reference["metadata"]["workers"],
        "prefetch_factor": 1,
        "cursor": reference["cursor"],
        "global_step": reference["global_step"],
        "sample_ids": consumed,
        "max_deltas": deltas,
        "tolerance": 5e-4,
        "deterministic_eval_required": "separate verify_v2_checkpoint PASS",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
