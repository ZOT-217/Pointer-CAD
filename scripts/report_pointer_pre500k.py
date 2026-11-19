#!/usr/bin/env python3
"""Summarize measured artifacts without turning missing experiments into zeroes."""

import argparse, json, statistics
from pathlib import Path


def mean(rows, key):
    vals = [r[key] for r in rows if r.get(key) is not None]
    return statistics.mean(vals) if vals else None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((a.root / "cohort/manifest.json").read_text())
    banks = json.loads((a.root / "bank-audit.json").read_text())
    gnn = json.loads((a.root / "gnn-cpu-audit.json").read_text())
    numerics = json.loads((a.root / "objective-numerics.json").read_text())
    decode = []
    parity = []
    errors = []
    pending = []
    for name in ["legacy-diagnosis-02", "legacy-diagnosis-new-02"]:
        p = a.root / name / "results.json"
        if not p.exists():
            pending.append(name)
            continue
        for r in json.loads(p.read_text()):
            decode.append(
                dict(
                    sample=r["identity"][1],
                    action=r["action"],
                    bank=r["bank"],
                    slots=r["slots"],
                    prefix=r["prefix"],
                    filter=r["filter"],
                    sets=r["sets"],
                    hit1=mean(r["slots_metrics"], "hit1"),
                    hit5=mean(r["slots_metrics"], "hit5"),
                    recall10=mean(r["slots_metrics"], "recall10"),
                    owner_accuracy=mean(r["slots_metrics"], "owner_hit"),
                    first_remaining_rank=r["slots_metrics"][0]["best_rank"],
                )
            )
        for line in (a.root / name / "metrics.jsonl").read_text().splitlines():
            r = json.loads(line)
            if r["phase"] == "prefix_parity":
                parity.append(r)
            if r["phase"] == "decode_failure":
                errors.append(r)
    free_path = a.root / "legacy-freegen-01/results.json"
    free = json.loads(free_path.read_text()) if free_path.exists() else None
    gs = []
    for v in gnn["variants"]:
        ps = v["parameters"]
        gs.append(
            dict(
                variant=v["variant"],
                parameters=len(ps),
                nonzero_gradients=sum(
                    x["grad_norm"] is not None and x["grad_norm"] > 0
                    for x in ps.values()
                ),
                nonzero_updates=sum(x["delta_norm"] > 0 for x in ps.values()),
                optimizer_state_steps=sorted(
                    set(x["optimizer_step"] for x in ps.values())
                ),
                gradient_norm=sum((x["grad_norm"] or 0) ** 2 for x in ps.values())
                ** 0.5,
                update_norm=sum(x["delta_norm"] ** 2 for x in ps.values()) ** 0.5,
                max_score_change=max(
                    abs(x - y)
                    for x, y in zip(v["logits"], gnn["variants"][0]["logits"])
                ),
            )
        )
    result = dict(
        status="Qwen3.5 controlled learning WAITING_FOR_SESSION_1; legacy/CPU evidence only",
        cohort={
            k: manifest[k]
            for k in [
                "counts",
                "independent_records",
                "examined_records",
                "materialized_bytes",
                "missing_historical",
            ]
        },
        actions={k: len(manifest[k]) for k in ["train", "heldout", "stress"]},
        bank_summary=banks["summary"],
        bank_stress=[
            {
                k: r[k]
                for k in [
                    "identity",
                    "action",
                    "slots",
                    "original_bank",
                    "eligible_initial_bank",
                    "eligible_after_gt_first_owner",
                    "active_counterfactual_bank",
                    "eligible_gt_coverage",
                    "active_counterfactual_gt_coverage",
                    "all_edges_of_body",
                ]
            }
            for r in banks["rows"]
            if r["split"] == "stress"
        ],
        gnn_cpu=gs,
        gnn_alignment={k: v for k, v in gnn.items() if k != "variants"},
        objective_numerics=numerics,
        legacy_decode=decode,
        prefix_parity=parity,
        decode_errors=errors,
        pending_legacy_runs=pending,
        legacy_freegen=free,
        qwen35_optimizer_updates=0,
        planned_controlled_updates=350,
    )
    (a.output / "measured-results.json").write_text(json.dumps(result, indent=2))
    lines = [
        "| Sample/action | Bank / GT count | GT-prefix Hit@1 / Hit@5 | Predicted-prefix set recall | + same-owner filter | Owner accuracy (full bank) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    keys = sorted({(r["sample"], r["action"]) for r in decode})
    for sample, action in keys:
        by = {
            (r["prefix"], r["filter"]): r
            for r in decode
            if r["sample"] == sample and r["action"] == action
        }
        if not all(
            k in by
            for k in [("gt", "off"), ("predicted", "off"), ("predicted", "owner")]
        ):
            continue
        gt, pr, own = (
            by[k] for k in [("gt", "off"), ("predicted", "off"), ("predicted", "owner")]
        )
        lines.append(
            f"| {sample}/{action} | {pr['bank']:,} / {pr['slots']} | {gt['hit1']:.2%} / {gt['hit5']:.2%} | {pr['sets'][0]['recall']:.2%} | {own['sets'][0]['recall']:.2%} | {pr['owner_accuracy']:.2%} |"
        )
    (a.output / "legacy-table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
