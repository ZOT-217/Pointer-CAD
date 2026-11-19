#!/usr/bin/env python3
"""Prepare new launch artifacts from a frozen Zero2CAD coverage selection."""

import json
import math
from scripts.prepare_pointer_v06_zero_balanced import (
    ROOT,
    OLD,
    OUT,
    lines,
    read,
    freeze,
    digest,
    rank,
)


def main():
    data = OUT / "data"
    s = read(data / "selection.json")
    summary = read(data / "selection-summary.json")
    keys = {r["sample_key"] for r in s["records"]}
    cached = [
        m
        for m in lines(OLD / "data/selected-metadata.jsonl")
        if m["sample_key"] in keys
    ]
    cached.sort(key=lambda m: rank(m["sample_key"]))
    pools = [[], [], [], []]
    for m in cached:
        for a in m["action_metadata"]:
            if a["atoms"] > 256 or a["native_entities"] > 256:
                continue
            kinds = a["pointer_kinds"]
            category = (
                0
                if "EDGE" in kinds
                else 1
                if "PROFILE" in kinds
                else 2
                if "FACE" in kinds
                else 3
                if not kinds
                else None
            )
            if category is not None:
                pools[category].append(
                    dict(
                        identity=m["record"]["identity"],
                        action=a["action"],
                        operation=a["operation"],
                        pointer_kinds=kinds,
                        native_entities=a["native_entities"],
                        action_atoms=a["atoms"],
                    )
                )
    assert all(len(p) >= 5 for p in pools)
    workload = [pools[r][a] for a in range(4) for r in range(4)] + [
        pools[r][4] for r in range(1, 4)
    ]
    assert len({(tuple(a["identity"]), a["action"]) for a in workload}) == 19
    freeze(data / "nccl-smoke-workload.json", workload)
    ids = {tuple(a["identity"]) for a in workload}
    rows = [r for r in s["records"] if tuple(r["identity"]) in ids]
    freeze(
        data / "nccl-smoke-selection.json",
        {
            **s,
            "records": rows,
            "distinct_train_records": len(rows),
            "development_records": [],
            "fit_record_identities": [r["identity"] for r in rows],
            "selection_purpose": "smoke",
            "actions_per_epoch": sum(r["actions"] for r in rows),
            "pointer_targets_per_epoch": sum(r["pointers"] for r in rows),
        },
    )
    for name in ("termination-probe-manifest.json", "freegen-manifest.json"):
        freeze(OUT / "evaluation" / name, read(OLD / "evaluation" / name))
    # Existing source identities and coarse source operation annotations only; no Arrow reread.
    source = {
        r["uuid"]: r for r in read(OLD / "data/source-metadata.json")["splits"]["train"]
    }
    annotations = []
    for row in lines(data / "candidate-features.jsonl"):
        m = source[row["record"]["physical_source"]["uuid"]]
        annotations.append(
            dict(
                key=row["key"],
                source_operation_families=m["source_operation_families"],
                source_operations_missing=m["source_operations_missing"],
                source_num_faces=m["num_faces"],
            )
        )
    target = data / "source-feature-annotations.jsonl"
    payload = "".join(json.dumps(r, sort_keys=True) + "\n" for r in annotations)
    if target.exists():
        assert target.read_text() == payload
    else:
        target.write_text(payload)
    c = read(ROOT / "config/pointer_v06_train500k_actions.json")
    for k in (
        "nested_train8k_records",
        "artifact_hashes",
        "evaluation_manifest_hashes",
    ):
        c.pop(k, None)
    n = s["actions_per_epoch"]
    updates = math.ceil(n / 16)
    c.update(
        experiment="B+ v0.6 Train500K Zero2CAD coverage-balanced",
        base_commit="cb65726eb3d7c79d0342908584bbccb38131b653",
        selection=str(data / "selection.json"),
        selection_sha256=digest(data / "selection.json"),
        selection_summary=str(data / "selection-summary.json"),
        split_policy=str(data / "split-policy.json"),
        output=str(OUT / "training/train500k-actions-ddp4-batch16-owner-state-context"),
        training_records=len(s["records"]),
        actions_per_epoch=n,
        pointer_targets_per_epoch=s["pointer_targets_per_epoch"],
        grammar_targets_per_epoch=summary["selected"]["grammar_targets"],
        updates_per_epoch=updates,
        expected_optimizer_updates=2 * updates,
        scheduler_T_max=2 * updates,
        final_block_actions_per_epoch=n % 16 or 16,
        comparability_note="Same global batch16 and guarded Batch2 as original Train500K; complete-record reselection only. CadQuarry deferred pending canonical images.",
        source_ratio={"Zero2CAD": {"records": 1.0, "actions": 1.0}},
        nesting_required=False,
    )
    c["memory_assumptions"]["selected_overlay_bytes"] = summary["selected"][
        "overlay_bytes"
    ]
    c["runtime_assumptions"]["post_smoke_formula"] = (
        f"production hours ~= {2 * updates} * representative seconds/update / 3600 + startup/eval/I/O; tiny smoke is not tail representative"
    )
    c["runtime_assumptions"]["training_hours_at_historical_mean"] = (
        2 * updates * c["runtime_assumptions"]["historical_mean_step_seconds"] / 3600
    )
    c["nccl_smoke"]["launcher"] = "config/pointer_v06_zero_balanced_nccl_smoke.sh"
    c["artifact_hashes"] = {
        str(p.relative_to(OUT)): digest(p)
        for p in sorted(data.iterdir())
        if p.suffix in (".json", ".jsonl")
    }
    c["evaluation_manifest_hashes"] = {
        p.name: digest(p) for p in sorted((OUT / "evaluation").glob("*manifest.json"))
    }
    freeze(ROOT / "config/pointer_v06_zero_balanced.json", c)
    freeze(OUT / "experiment.json", c)
    for old, new in [
        (
            "pointer_v06_train500k_actions_ddp4_acp.sh",
            "pointer_v06_zero_balanced_ddp4.sh",
        ),
        (
            "pointer_v06_train500k_nccl_smoke.sh",
            "pointer_v06_zero_balanced_nccl_smoke.sh",
        ),
        ("pointer_v06_train500k_evaluate.sh", "pointer_v06_zero_balanced_evaluate.sh"),
    ]:
        text = (
            (ROOT / "config" / old)
            .read_text()
            .replace(str(OLD), str(OUT))
            .replace(
                "scripts.check_pointer_v06_train500k_manifest",
                "scripts.check_pointer_v06_zero_balanced",
            )
        )
        if "nccl_smoke" in old:
            # Existing runtime smoke uses this same 62502-step cosine horizon.
            assert 2 * updates == 62502
        if "evaluate" in old:
            text = text.replace('STEP="${2:-62502}"', f'STEP="${{2:-{2 * updates}}}"')
        target = ROOT / "config" / new
        if target.exists():
            assert target.read_text() == text
        else:
            target.write_text(text)
            target.chmod(0o755)
    print(
        json.dumps(
            dict(
                records=len(s["records"]),
                actions=n,
                updates_per_epoch=updates,
                total_updates=2 * updates,
            )
        )
    )


if __name__ == "__main__":
    main()
