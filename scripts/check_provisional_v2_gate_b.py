#!/usr/bin/env python3
"""Held-out Gate B decision from paired action metrics; does not launch Stage C."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--provisional", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint-verification", type=Path, required=True)
    parser.add_argument("--resume-evidence", type=Path, required=True)
    args = parser.parse_args()
    audit = json.loads((args.provisional / "audit.json").read_text())
    run_data = json.loads((args.run / "run_data.json").read_text())
    if run_data["split_sha256"] != audit["split_sha256"]:
        raise ValueError("Gate B run used another held-out split")
    metrics = [
        json.loads(line)
        for line in (args.run / "metrics.jsonl").read_text().splitlines()
    ]
    before = next(
        (row for row in metrics if row.get("stage") == "heldout_before"), None
    )
    final = next(
        (row for row in reversed(metrics) if row.get("stage") == "heldout_final"), None
    )
    if before is None or final is None:
        raise ValueError("Gate B needs baseline and final held-out evaluations")
    baseline, trained = before["metrics"], final["metrics"]
    prior = {json.dumps(row["id"]): row["loss"] for row in baseline["per_action"]}
    after = {json.dumps(row["id"]): row["loss"] for row in trained["per_action"]}
    if prior.keys() != after.keys():
        raise ValueError("paired held-out action IDs changed")
    # Bootstrap original records, so several actions from one sample never
    # masquerade as independent held-out observations.
    from collections import defaultdict

    grouped = defaultdict(list)
    for key in sorted(prior):
        grouped[tuple(json.loads(key)[0][:2])].append(prior[key] - after[key])
    improvements = [sum(values) / len(values) for values in grouped.values()]
    rng = random.Random(20261012)
    bootstrap = sorted(
        sum(rng.choices(improvements, k=len(improvements))) / len(improvements)
        for _ in range(2000)
    )
    lower_90 = bootstrap[100]
    relative = (baseline["mean_action_loss"] - trained["mean_action_loss"]) / max(
        1e-9, baseline["mean_action_loss"]
    )
    reasons = []
    verification = json.loads(args.checkpoint_verification.read_text())
    if (
        verification.get("status") != "PASS"
        or verification.get("global_step") != final["global_step"]
        or verification.get("manifest_sha256") != audit["manifest_sha256"]
        or verification.get("split_sha256") != audit["split_sha256"]
    ):
        reasons.append("final trained checkpoint failed strict reload/logit parity")
    if (
        verification.get("action") is None
        or max(verification.get("head_max_delta", {"missing": 1}).values()) > 1e-4
    ):
        reasons.append("forced-prefix head logit parity is absent")
    resume = json.loads(args.resume_evidence.read_text())
    if (
        resume.get("status") != "PASS"
        or resume.get("world_size") != 2
        or resume.get("manifest_sha256") != audit["manifest_sha256"]
        or resume.get("split_sha256") != audit["split_sha256"]
    ):
        reasons.append("2-GPU optimizer-boundary resume evidence is absent")
    if len(grouped) < 64:
        reasons.append("fewer than 64 independent original held-out samples")
    if not 128 <= len(run_data["train_record_identities"]) <= 512:
        reasons.append("B training subset was outside 128-512 admitted records")
    if baseline["actions"] < 128 or trained["actions"] != baseline["actions"]:
        reasons.append("held-out action sample is too small or changed")
    if len(trained["operations"]) < 4 or not {"Sketch", "ExtrudeFeature"} <= set(
        trained["operations"]
    ):
        reasons.append("held-out operation coverage is too narrow")
    if relative < 0.02 or lower_90 <= 0:
        reasons.append("paired held-out loss improvement is not credible")
    if trained["grammar_accuracy"] < baseline["grammar_accuracy"] - 0.02:
        reasons.append("grammar accuracy regressed by more than two points")
    guarded = {}
    for head, denominator, metric, max_regression in (
        ("pointer", "pointer_slots", "pointer_top1_rate", 0.10),
        ("scalar", "scalar_components", "scalar_mae", 0.20),
        ("record", "record_components", "record_mae", 0.20),
    ):
        enough = min(baseline[denominator], trained[denominator]) >= (
            50 if head == "pointer" else 30
        )
        guarded[head] = {
            "supervised_count": min(baseline[denominator], trained[denominator]),
            "gated": enough,
            "baseline": baseline[metric],
            "trained": trained[metric],
        }
        if not enough:
            continue
        if head == "pointer" and trained[metric] < baseline[metric] - max_regression:
            reasons.append("pointer top-1 regression exceeds ten points")
        if head != "pointer" and trained[metric] > baseline[metric] * (
            1 + max_regression
        ):
            reasons.append(f"{head} MAE regression exceeds twenty percent")
    result = {
        "format": "stage2-vlm-v2-gate-b-v1",
        "verdict": "FAIL" if reasons else "PASS",
        "manifest_sha256": audit["manifest_sha256"],
        "split_sha256": audit["split_sha256"],
        "train_records": len(run_data["train_record_identities"]),
        "heldout_actions": baseline["actions"],
        "heldout_original_samples": len(grouped),
        "final_global_step": final["global_step"],
        "heldout_relative_loss_improvement": relative,
        "paired_improvement_bootstrap_lower_90": lower_90,
        "grammar": {
            "tokens": trained["grammar_tokens"],
            "baseline_accuracy": baseline["grammar_accuracy"],
            "trained_accuracy": trained["grammar_accuracy"],
        },
        "sparse_head_rules": guarded,
        "reasons": reasons,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
