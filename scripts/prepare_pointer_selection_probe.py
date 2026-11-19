#!/usr/bin/env python3
"""Read a bounded prefix of existing overlays; never compile or rewrite assets."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from models.crs_pointercad.selection import selection_role


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selection", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    src = json.loads(args.selection.read_text())
    root = Path(src["overlay_root"])
    args.output.mkdir(parents=True, exist_ok=True)
    pools = {}
    rows_by_id = {}
    examined = {}
    for split, field, cap in [
        ("train", "records", 64),
        ("heldout", "development_records", 64),
    ]:
        pool = []
        count = 0
        for row in src[field][:cap]:
            count += 1
            identity = tuple(row["identity"])
            rows_by_id[identity] = row
            sup = json.loads((root / row["overlay"]).read_text())["supervision"]
            groups = defaultdict(list)
            for p in sup["pointer_targets"]:
                groups[p["action_index"]].append(p)
            for boundary in sup["command"]["action_boundaries"]:
                action = boundary["action_index"]
                ps = groups[action]
                if not ps:
                    continue
                op = sup["command"]["tokens"][boundary["start"]]
                roles = [selection_role(op, p["field"], p["kind"], action) for p in ps]
                sizes = [
                    len(sup["candidate_banks"][p["candidate_bank"]]["candidates"])
                    for p in ps
                ]
                n = len(ps)
                bank = max(sizes)
                is_set = all(r.unordered for r in roles)
                if n > 96 or bank > 2500 or (not is_set and n > 4):
                    continue
                category = (
                    ("long" if n >= 32 else "medium" if n >= 8 else "short")
                    if is_set
                    else "single_or_ordered"
                )
                bucket = f"{category}/{'large' if bank > 128 else 'small'}"
                pool.append(
                    dict(
                        identity=list(identity),
                        action=action,
                        slots=n,
                        bank=bank,
                        bucket=bucket,
                        operation=op,
                    )
                )
            if (
                len(pool) >= (80 if split == "train" else 160)
                and count >= 16
                and (
                    split != "train"
                    or any(x["bucket"].startswith("long") for x in pool)
                    and any(
                        x["bucket"].endswith("/large")
                        and not x["bucket"].startswith("single")
                        for x in pool
                    )
                )
            ):
                break
        pools[split] = pool
        examined[split] = count
    chosen = {}
    for split, limit in [("train", 24), ("heldout", 64)]:
        groups = defaultdict(list)
        for item in pools[split]:
            groups[item["bucket"]].append(item)
        selected = []
        while len(selected) < limit and any(groups.values()):
            for group in sorted(groups):
                if groups[group] and len(selected) < limit:
                    selected.append(groups[group].pop(0))
        chosen[split] = selected
    allkeys = {tuple(x["identity"]) for group in chosen.values() for x in group}
    # Keep original split membership. Corpus construction will read selected records only.
    selection = {
        **src,
        "records": [
            rows_by_id[k]
            for k in sorted(allkeys)
            if k in {tuple(x["identity"]) for x in chosen["train"]}
        ],
        "development_records": [
            rows_by_id[k]
            for k in sorted(allkeys)
            if k in {tuple(x["identity"]) for x in chosen["heldout"]}
        ],
        "_index_path": str(args.selection),
        "_overlay_root": str(root),
    }
    selection.update(
        selection_purpose="smoke",
        distinct_train_records=len(selection["records"]),
        fixed_validation_records=len(selection["validation_records"]),
        actions_per_epoch=sum(r["actions"] for r in selection["records"]),
        pointer_targets_per_epoch=sum(r["pointers"] for r in selection["records"]),
        fit_record_identities=[r["identity"] for r in selection["records"]],
        source_selection=str(args.selection),
        probe_action_manifest=str(args.output / "manifest.json"),
    )
    (args.output / "selection.json").write_text(json.dumps(selection, indent=2))
    result = {
        "source_selection": str(args.selection),
        "examined_records": examined,
        "train": chosen["train"],
        "heldout": chosen["heldout"],
        "counts": {k: dict(Counter(x["bucket"] for x in v)) for k, v in chosen.items()},
    }
    (args.output / "manifest.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({"examined": examined, "counts": result["counts"]}))


if __name__ == "__main__":
    main()
