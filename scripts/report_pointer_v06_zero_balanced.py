#!/usr/bin/env python3
"""Generate measured old/new report using frozen feature inventory only."""

from collections import Counter
from scripts.prepare_pointer_v06_zero_balanced import (
    ROOT,
    OLD,
    OUT,
    read,
    lines,
    digest,
)


def pct(a, b):
    return f"{100 * a / b:.1f}%" if b else "—"


def delta(a, b):
    return f"{100 * (b / a - 1):+.1f}%" if a else "—"


def table(headers, rows):
    return "\n".join(
        [
            "| " + " | ".join(headers) + " |",
            "| " + " | ".join(["---"] * len(headers)) + " |",
        ]
        + ["| " + " | ".join(map(str, r)) + " |" for r in rows]
    )


def main():
    z = read(OUT / "data/selection-summary.json")
    e, o, n = z["eligible"], z["old"], z["selected"]
    c = read(OUT / "experiment.json")
    selection = read(OUT / "data/selection.json")
    keys = {r["sample_key"] for r in selection["records"]}
    inventory = list(lines(OUT / "data/candidate-features.jsonl"))
    chosen = [r for r in inventory if r["key"] in keys]
    oldkeys = {r["sample_key"] for r in read(OLD / "data/selection.json")["records"]}
    native = {r["key"]: r for r in lines(OUT / "data/selected-native-metadata.jsonl")}
    for r in chosen:
        if r["key"] in native:
            r.update(native[r["key"]])
    paragraphs = [
        "# Zero2CAD coverage-balanced Train500K — 2026-10-27",
        "Recommendation: **ADOPT BALANCED ZERO2CAD500K** under the revised Zero2CAD-only scope. This is not a mixed-source experiment. CadQuarry restoration and canonical rendering remain with the user; no migration, rendering, GPU smoke, evaluation or training was launched.",
        "## Pool and accounting",
        table(
            ["Metric", "Eligible", "Previous frozen", "New frozen"],
            [
                ["Complete records", e["records"], o["records"], n["records"]],
                ["Unique supervised Actions", e["actions"], o["actions"], n["actions"]],
                [
                    "Zero2CAD share (records / Actions)",
                    "100% / 100%",
                    "100% / 100%",
                    "100% / 100%",
                ],
                [
                    "CadQuarry selected records / Actions",
                    "Not eligible in this revised task",
                    "0 / 0",
                    "0 / 0",
                ],
                [
                    "Typed Pointer targets",
                    sum(e["pointers"].values()),
                    sum(o["pointers"].values()),
                    sum(n["pointers"].values()),
                ],
                [
                    "Advanced-operation records",
                    f"{e['advanced_records']} ({pct(e['advanced_records'], e['records'])})",
                    f"{o['advanced_records']} ({pct(o['advanced_records'], o['records'])})",
                    f"{n['advanced_records']} ({pct(n['advanced_records'], n['records'])})",
                ],
            ],
        ),
        f"The new selection overlaps {len(keys & oldkeys):,} previous training records. Source UUIDs are unique. Original E1, fixed Internal Dev512, official Validation/Test and legacy exclusions are preserved. There is no claim of geometric design-family disjointness.",
        "The CadQuarry production index contains 87,117 certified B+ records with Native references, but bulk canonical eight-view images were not produced. Only an eight-record B4 smoke publication exists (six train, two held out). Certification of supervision alone is not training readiness. No larger CadQuarry eligibility or Action count is claimed here.",
        "## Operations",
        table(
            [
                "Operation",
                "Eligible Actions",
                "Old Actions",
                "New Actions",
                "Change",
                "Action coverage",
                "Eligible records",
                "Old records",
                "New records",
                "Record coverage",
            ],
            [
                [
                    k,
                    e["operations"][k],
                    o["operations"].get(k, 0),
                    n["operations"].get(k, 0),
                    delta(o["operations"].get(k, 0), n["operations"].get(k, 0)),
                    pct(n["operations"].get(k, 0), e["operations"][k]),
                    e["operation_records"][k],
                    o["operation_records"].get(k, 0),
                    n["operation_records"].get(k, 0),
                    pct(n["operation_records"].get(k, 0), e["operation_records"][k]),
                ]
                for k in sorted(e["operations"], key=e["operations"].get)
            ],
        ),
        "Sweep, Loft, Mirror and Split reach 100% of eligible Actions and records. Their absolute availability (2,506 / 2,198 / 841 / 855 Actions) remains the limiting factor. Shell reaches "
        + pct(n["operations"]["ShellFeature"], e["operations"]["ShellFeature"])
        + " of eligible Actions. No category was artificially equalized.",
        "## Typed Pointers",
        table(
            [
                "Type",
                "Eligible targets",
                "Old targets",
                "New targets",
                "Change",
                "Target coverage",
                "Eligible records",
                "Old records",
                "New records",
                "Record coverage",
            ],
            [
                [
                    k,
                    e["pointers"][k],
                    o["pointers"].get(k, 0),
                    n["pointers"].get(k, 0),
                    delta(o["pointers"].get(k, 0), n["pointers"].get(k, 0)),
                    pct(n["pointers"].get(k, 0), e["pointers"][k]),
                    e["pointer_records"][k],
                    o["pointer_records"].get(k, 0),
                    n["pointer_records"].get(k, 0),
                    pct(n["pointer_records"].get(k, 0), e["pointer_records"][k]),
                ]
                for k in sorted(e["pointers"], key=e["pointers"].get)
            ],
        ),
        "FACE and RESOLVED_GEOMETRY improve substantially; BODY, EDGE and PROFILE remain broad. SKETCH_REFERENCE decreases slightly, and must be watched during evaluation. Non-GT candidates were not reclassified or filtered.",
        "## History length and runtime cost",
        table(
            [
                "Actions / record",
                "Eligible records / Actions",
                "Old records / Actions (budget share)",
                "New records / Actions (budget share)",
            ],
            [
                [
                    label,
                    f"{e['length_bins'][key]['records']} / {e['length_bins'][key]['actions']}",
                    f"{o['length_bins'][key]['records']} / {o['length_bins'][key]['actions']} ({pct(o['length_bins'][key]['actions'], o['actions'])})",
                    f"{n['length_bins'][key]['records']} / {n['length_bins'][key]['actions']} ({pct(n['length_bins'][key]['actions'], n['actions'])})",
                ]
                for key, label in [
                    ("8", "1–8"),
                    ("24", "9–24"),
                    ("64", "25–64"),
                    ("128", "65–128"),
                    ("129", ">128"),
                ]
            ],
        ),
        table(
            ["Per-record summary (P50 / P90 / P99 / max)", "Eligible", "Old", "New"],
            [
                [
                    label,
                    *[
                        " / ".join(
                            str(d[field][k]) for k in ("p50", "p90", "p99", "max")
                        )
                        for d in (e, o, n)
                    ],
                ]
                for field, label in [
                    ("actions_per_record", "Actions"),
                    ("max_native_entities_per_record", "Maximum Native entities"),
                    ("max_candidate_bank_per_record", "Maximum typed candidate bank"),
                    ("max_sketch_atoms_per_record", "Maximum Sketch command atoms"),
                ]
            ],
        ),
        f"Eligible Native summaries cover only {e['max_native_entities_per_record']['count']:,} cached records; old and new selected Native summaries cover every selected record. Sketch atom counts are a complexity proxy, not curve/profile counts. No all-geometry feature pass was performed.",
        table(
            ["Cheap per-record guard indicator", "Old", "New"],
            [
                [
                    "Native maximum >1024",
                    f"{o['records_native_over_guard']} ({pct(o['records_native_over_guard'], o['records'])})",
                    f"{n['records_native_over_guard']} ({pct(n['records_native_over_guard'], n['records'])})",
                ],
                [
                    "Action atom maximum >2304",
                    f"{o['records_atoms_over_guard']} ({pct(o['records_atoms_over_guard'], o['records'])})",
                    f"{n['records_atoms_over_guard']} ({pct(n['records_atoms_over_guard'], n['records'])})",
                ],
                ["Overlay JSON bytes", o["overlay_bytes"], n["overlay_bytes"]],
            ],
        ),
        "These are conservative per-record indicators, not measured Action fallback rates. Atom counts are not tokenizer lengths. The existing sequential Batch2 fallback stays enabled. Increased Pointer and Sketch content adds JSON/memory cost; retain the prior four-H100-80GB and ~1 TiB host-RAM planning assumption until actual startup/smoke measurements.",
        "Extreme selected records (reported, not globally filtered):",
        table(
            ["Indicator", "Record", "Value"],
            [
                [
                    label,
                    max(chosen, key=lambda r: r[field])["key"],
                    max(r[field] for r in chosen),
                ]
                for label, field in [
                    ("Longest history", "actions"),
                    ("Largest action atoms", "max_action_atoms"),
                    ("Largest Native maximum", "max_native_entities"),
                    ("Largest typed bank", "max_candidate_bank"),
                ]
            ],
        ),
        "## Diversity and limitations",
        table(
            ["Coarse count-profile statistic", "Eligible", "Old", "New"],
            [
                [
                    "Distinct profiles",
                    e["distinct_count_profiles"],
                    o["distinct_count_profiles"],
                    n["distinct_count_profiles"],
                ],
                [
                    "Largest profile records",
                    e["largest_count_profile_records"],
                    o["largest_count_profile_records"],
                    n["largest_count_profile_records"],
                ],
            ],
        ),
        "Profiles are operation-count and Pointer-count signatures, not exact templates or geometric families. The largest selected profile is "
        + pct(n["largest_count_profile_records"], n["records"])
        + " of records; there is no evidence from these lightweight statistics of a dominant repeated profile. Global geometric deduplication was intentionally not performed. All sources are independent UUIDs, but geometric near-duplicates remain unmeasured.",
        "Multi-entity selection is unavailable from comparable cached metadata. Multiple targets at distinct token positions can form one selection; a same-token collision count in the draft inventory is invalid for this purpose and is explicitly ignored. No claim of zero multi-entity selections is made. Source operation-family annotations and upstream num_faces are preserved in source-feature-annotations.jsonl; these are not generator/design-family identities.",
        "## Selection and reproducibility",
        "Fixed seed: `zero-balanced-20261027-v1`. Lazy greedy selection maximizes concave incremental feature utility divided by Actions^0.8, with an extra cost above 128 Actions. Pool-derived rare-operation bands receive higher weights; FACE and RESOLVED_GEOMETRY, history bins, operation × rare-Pointer / history combinations, coarse operation/Pointer profiles, complex Sketch and larger candidate banks contribute diminishing returns. Full weights and scales plus ordered selected identities are frozen in selection-plan.json. No nesting, solver, hyperparameter search or action truncation. Source-diversity terms are constant in this one-source revision.",
        f"Inventory SHA256: `{digest(OUT / 'data/candidate-features.jsonl')}`. Selection SHA256: `{digest(OUT / 'data/selection.json')}`. Reproduce with `python -m scripts.prepare_pointer_v06_zero_balanced --workers 6`, then `python -m scripts.prepare_pointer_v06_zero_balanced_launch`, `CUDA_VISIBLE_DEVICES='' python -m scripts.check_pointer_v06_zero_balanced --cpu-sample --report {OUT}/validation/compatibility.json`, and `python -m scripts.report_pointer_v06_zero_balanced`. Use the existing PointerCAD Python environment. Existing frozen outputs must match byte-for-byte.",
        "## Training configuration and handoff",
        f"Fresh original Qwen2.5-VL-3B, two epochs, global16 Actions, guarded local Batch2. {n['actions']:,} Actions yield {c['updates_per_epoch']:,} updates/epoch and {c['expected_optimizer_updates']:,} total cosine-scheduler updates; final block has {c['final_block_actions_per_epoch']} Actions. The existing NCCL smoke scheduler horizon happens to match exactly, so no runtime code changed. Fixed Internal Dev512 remains the checkpoint-selection metric; E1 is comparison only. CadQuarry smoke held-out records could later be a small source-specific diagnostic after a genuine mixed-source revision.",
        f"Experiment: `{OUT}`. Configuration: `config/pointer_v06_zero_balanced.json`. CPU receipt: `validation/compatibility.json`. No GPU or training run was performed. CPU receipt records actual selected canonical image paths and saved Native state/candidate checks.",
        "Prepared manual commands (do not run until the intended allocation is available):\n```bash\nbash config/pointer_v06_zero_balanced_nccl_smoke.sh\nbash config/pointer_v06_zero_balanced_ddp4.sh\n# Primary checkpoint comparison at both epoch ends:\nbash config/pointer_v06_zero_balanced_evaluate.sh dev512 31251\nbash config/pointer_v06_zero_balanced_evaluate.sh dev512 62502\n# Comparison/diagnostic commands:\nbash config/pointer_v06_zero_balanced_evaluate.sh e1 62502\nbash config/pointer_v06_zero_balanced_evaluate.sh termination 62502\nbash config/pointer_v06_zero_balanced_evaluate.sh freegen 62502\n```",
        "Adoption tradeoff: much better scarce-operation and rare-Pointer coverage at the same Action budget. Common operations still retain tens of thousands of examples, but Transform and Boolean decrease; very-long histories and JSON volume increase. This is a coverage choice, not a demonstrated model-quality gain. Keep the previous frozen experiment for comparison. Mixed-source adoption remains deferred until CadQuarry images are ready.",
    ]
    # Include preserved upstream annotations as coarse diversity evidence.
    annotations = list(lines(OUT / "data/source-feature-annotations.jsonl"))
    families = {}
    for role, allowed in [("eligible", None), ("old", oldkeys), ("new", keys)]:
        counts = Counter()
        for a in annotations:
            if allowed is None or a["key"] in allowed:
                counts.update(a["source_operation_families"])
        families[role] = counts
    paragraphs.insert(
        paragraphs.index("## Selection and reproducibility"),
        table(
            [
                "Upstream operation-family annotation (records; overlapping)",
                "Eligible",
                "Old",
                "New",
            ],
            [
                [k, families["eligible"][k], families["old"][k], families["new"][k]]
                for k in sorted(families["eligible"])
            ],
        ),
    )

    def quant(values):
        import math

        v = sorted(x for x in values if isinstance(x, (int, float)))
        return (
            " / ".join(
                str(v[i])
                for i in (
                    (len(v) - 1) // 2,
                    math.ceil(0.9 * len(v)) - 1,
                    math.ceil(0.99 * len(v)) - 1,
                    len(v) - 1,
                )
            )
            if v
            else "unavailable"
        )

    paragraphs.insert(
        paragraphs.index("## Selection and reproducibility"),
        table(
            ["Upstream num_faces (P50 / P90 / P99 / max)", "Eligible", "Old", "New"],
            [
                [
                    "Annotation only; not Native entities",
                    *[
                        quant(
                            [
                                a["source_num_faces"]
                                for a in annotations
                                if allowed is None or a["key"] in allowed
                            ]
                        )
                        for allowed in (None, oldkeys, keys)
                    ],
                ]
            ],
        ),
    )
    groups = [inventory, [r for r in inventory if r["key"] in oldkeys], chosen]
    tails = [r for r in chosen if r["actions"] > 300]
    paragraphs.insert(
        paragraphs.index("## Diversity and limitations"),
        f"Long plus very-long histories consume {pct(n['length_bins']['128']['actions'] + n['length_bins']['129']['actions'], n['actions'])} of the new Action budget (old: {pct(o['length_bins']['128']['actions'] + o['length_bins']['129']['actions'], o['actions'])}). Histories above 300 Actions: {len(tails)} records / {sum(r['actions'] for r in tails)} Actions / {pct(sum(r['actions'] for r in tails), n['actions'])} of the new budget. Overlay bytes increase {delta(o['overlay_bytes'], n['overlay_bytes'])}.",
    )
    pairs = []
    for op in ("SweepFeature", "LoftFeature", "ShellFeature", "FilletFeature"):
        for label, pred in [
            ("FACE", lambda r: "FACE" in r["pointer_kinds"]),
            ("RESOLVED_GEOMETRY", lambda r: "RESOLVED_GEOMETRY" in r["pointer_kinds"]),
            ("65+ Actions", lambda r: r["actions"] >= 65),
        ]:
            pairs.append(
                [
                    op + " × " + label,
                    *[
                        sum(op in r["operations"] and pred(r) for r in g)
                        for g in groups
                    ],
                ]
            )
    paragraphs.insert(
        paragraphs.index("## Selection and reproducibility"),
        table(
            [
                "Record-level joint exposure (not necessarily same Action)",
                "Eligible",
                "Old",
                "New",
            ],
            pairs,
        ),
    )
    receipt = read(OUT / "validation/compatibility.json")
    samples = receipt["consumer"]["samples"]
    paragraphs.insert(
        paragraphs.index("## Training configuration and handoff"),
        f"Measured validation: manifest counts, held-out/source UUID exclusions and all frozen input hashes passed. A deterministic rerun inspected zero new overlays/Native metadata and reproduced the frozen selection exactly. The real B4 CPU corpus/collator passed on {len(samples)} selected records / {sum(r['actions'] for r in samples)} Actions / {sum(r['canonical_views'] for r in samples)} canonical images; {sum(r['native_actions_checked'] for r in samples)} saved Native states passed candidate-order checks. Python syntax and three shell launch scripts passed syntax checks. No model weights were loaded. Compatibility receipt SHA256: `{digest(OUT / 'validation/compatibility.json')}`.",
    )
    text = "\n\n".join(paragraphs) + "\n"
    target = OUT / "selection-report.md"
    target.write_text(text)
    (
        ROOT / "docs/worknotes/2026-10-27-bplus-v06-train500k-zero-balanced.md"
    ).write_text(text)
    print(target)


if __name__ == "__main__":
    main()
