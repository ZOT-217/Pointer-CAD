#!/usr/bin/env python3
"""Read saved pre-action Native state only. No geometry replay, hashes or GT filter."""

import argparse, json
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile
from models.crs_pointercad.selection import selection_role


def key(k):
    return k["kind"], k["owner"], k["local_index"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cohort", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    s = json.loads((a.cohort / "selection.json").read_text())
    m = json.loads((a.cohort / "manifest.json").read_text())
    records = {
        tuple(r["identity"]): r
        for f in ["records", "development_records"]
        for r in s[f]
    }
    jobs = defaultdict(list)
    for split in ["train", "heldout", "stress"]:
        for r in m[split]:
            jobs[tuple(r["identity"])].append((split, r))
    rows = []
    for identity, items in jobs.items():
        rec = records[identity]
        sup = json.loads(Path(rec["overlay"]).read_text())["supervision"]
        with ZipFile(Path(rec["native_record"]).parent / "record.pack") as pack:
            for split, row in items:
                ps = [
                    p
                    for p in sup["pointer_targets"]
                    if p["action_index"] == row["action"]
                ]
                if not all(
                    selection_role(row["operation"], p["field"], p["kind"]).unordered
                    for p in ps
                ):
                    continue
                step = row["action"] + sup["execution"]["action_offset"]
                state = json.loads(pack.read(f"step-{step:06d}/state.json"))
                bank = sup["candidate_banks"][ps[0]["candidate_bank"]]["candidates"]
                keys = [key(c["key"]) for c in bank]
                assert keys == [key(c["key"]) for c in state["candidates"]["EDGE"]]
                gt = {key(p["target_candidate"]) for p in ps}
                active = set(state["active_bodies"])
                eligible = {k for k in keys if k[1] in active}
                owners = {k[1] for k in gt}
                owner_counts = Counter(k[1] for k in keys)
                owner_set = {k for k in keys if k[1] in owners}
                rows.append(
                    dict(
                        **{k: v for k, v in row.items() if k != "split"},
                        split=split,
                        original_bank=len(keys),
                        active_counterfactual_bank=len(eligible),
                        eligible_initial_bank=len(keys),
                        eligible_after_gt_first_owner=len(owner_set),
                        active_bodies=len(active),
                        active_counterfactual_gt_coverage=len(gt & eligible) / len(gt),
                        eligible_gt_coverage=len(gt & owner_set) / len(gt),
                        gt_owners=sorted(owners),
                        gt_owner_edges=len(owner_set),
                        all_edges_of_body=len(owners) == 1 and gt == owner_set,
                        serialized_pointer_atoms=sum(
                            p["span"]["end"] - p["span"]["start"] for p in ps
                        ),
                        owner_counts=dict(owner_counts),
                    )
                )
                print(
                    json.dumps(
                        {
                            k: rows[-1][k]
                            for k in [
                                "identity",
                                "action",
                                "split",
                                "original_bank",
                                "active_counterfactual_bank",
                                "active_counterfactual_gt_coverage",
                                "all_edges_of_body",
                            ]
                        }
                    ),
                    flush=True,
                )
    summary = {}
    for split in ["train", "heldout", "stress"]:
        for source in ["zero2cad", "cadquarry", "cadevolve"]:
            group = [r for r in rows if r["split"] == split and r["source"] == source]
            if not group:
                continue
            hits = [r for r in group if r["all_edges_of_body"]]
            summary[split + "/" + source] = dict(
                lists=len(group),
                independent_records=len({tuple(r["identity"]) for r in group}),
                exact_all_edges=len(hits),
                slots=sum(r["slots"] for r in group),
                covered_gt=sum(r["eligible_gt_coverage"] == 1 for r in group),
                full_bank=sum(r["original_bank"] for r in group),
                active_counterfactual_bank=sum(
                    r["active_counterfactual_bank"] for r in group
                ),
                all_edges_slots=sum(r["slots"] for r in hits),
                all_edges_pointer_atoms=sum(
                    r["serialized_pointer_atoms"] for r in hits
                ),
                operation_counts=dict(Counter(r["operation"] for r in hits)),
            )
    a.output.write_text(
        json.dumps(
            dict(
                rows=rows,
                summary=summary,
                frequency_scope="selected, EDGE-enriched diagnostic cohort; not corpus prevalence",
                routing="oracle GT-owner sizes are audit ceilings only; never used to filter inference",
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
