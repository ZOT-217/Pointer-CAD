#!/usr/bin/env python3
"""Bounded, record-disjoint three-source cohort; reuses certified Native/B+ only."""

import argparse
from collections import Counter, defaultdict, deque
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil

from models.crs_pointercad.selection import selection_role


def key(k):
    return k["kind"], k["owner"], k["local_index"]


def choose(pool, n):
    groups = defaultdict(deque)
    # Round-robin across records as well as strata prevents one long history
    # from being mistaken for many independent large-bank examples.
    for r in pool:
        groups[(r["source"], r["bucket"])].append(r)
    out = []
    counts = Counter()
    while len(out) < n and any(groups.values()):
        for g in sorted(groups):
            if not groups[g] or len(out) == n:
                continue
            rows = list(groups[g])
            j = min(range(len(rows)), key=lambda j: counts[tuple(rows[j]["identity"])])
            row = rows.pop(j)
            groups[g] = deque(rows)
            out.append(row)
            counts[tuple(row["identity"])] += 1
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--package", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--train-actions", type=int, default=192)
    ap.add_argument("--heldout-actions", type=int, default=64)
    ap.add_argument("--records-per-source", type=int, default=32)
    a = ap.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    spec = importlib.util.spec_from_file_location(
        "canonical_reader", a.package / "package/reader.py"
    )
    reader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reader)
    pools = {}
    records = {}
    overlays = {}
    audits = []
    failures = []
    examined = Counter()
    historical = {
        "sample-52520": 88,
        "sample-67380": 104,
        "sample-11628": 5,
        "sample-37960": 33,
    }
    for split, file in [
        ("train", "train_records.jsonl"),
        ("heldout", "val_records.jsonl"),
    ]:
        by_source = defaultdict(list)
        for r in reader.iter_records(a.package / "indexes" / file):
            if r["eligibility"].get("aoss_assets_complete"):
                by_source[r["source"]].append(r)
        selected = []
        for source, rows in by_source.items():
            # A bounded metadata-selected sample, NOT a population frequency estimate.
            ordinary = rows[: a.records_per_source // 2]
            with_edges = [
                r
                for r in rows
                if r["operation_histogram"].get("FilletFeature", 0)
                + r["operation_histogram"].get("ChamferFeature", 0)
            ]
            large = sorted(
                with_edges,
                key=lambda r: r.get("complexity", {}).get("max_candidate_bank") or 0,
                reverse=True,
            )[:8]
            special = [r for r in rows if r["identity"][1] in historical]
            selected.extend(
                {
                    r["record_key"]: r
                    for r in ordinary
                    + large
                    + with_edges[: a.records_per_source // 2]
                    + special
                }.values()
            )
        pool = []
        for r in selected:
            identity = tuple(r["identity"])
            examined[split + "/" + r["source"]] += 1
            try:
                o = reader.read_json(r["assets"]["existing_bplus"])
            except (OSError, KeyError, ValueError) as e:
                failures.append({"record": r["record_key"], "error": str(e)})
                continue
            records[identity] = r
            overlays[identity] = o
            s = o["supervision"]
            groups = defaultdict(list)
            for p in s["pointer_targets"]:
                groups[p["action_index"]].append(p)
            for b in s["command"]["action_boundaries"]:
                act = b["action_index"]
                ps = groups[act]
                if not ps:
                    continue
                op = s["command"]["tokens"][b["start"]]
                roles = [selection_role(op, p["field"], p["kind"], act) for p in ps]
                n = len(ps)
                bank = max(
                    len(s["candidate_banks"][p["candidate_bank"]]["candidates"])
                    for p in ps
                )
                is_set = all(x.unordered for x in roles)
                category = (
                    ("long" if n >= 32 else "medium" if n >= 8 else "short")
                    if is_set
                    else "single"
                    if n == 1
                    else "ordered"
                )
                size = (
                    "extreme"
                    if bank > 5000
                    else "large"
                    if bank > 128
                    else "medium"
                    if bank > 32
                    else "small"
                )
                row = dict(
                    identity=list(identity),
                    source=r["source"],
                    action=act,
                    slots=n,
                    bank=bank,
                    bucket=category + "/" + size,
                    operation=op,
                    record_key=r["record_key"],
                )
                # Keep stress actions out of training, by entire record.
                if identity[1] in historical:
                    row["historical_stress"] = act == historical[identity[1]]
                if is_set:
                    candidates = s["candidate_banks"][ps[0]["candidate_bank"]][
                        "candidates"
                    ]
                    gt = {key(p["target_candidate"]) for p in ps}
                    owners = {k[1] for k in gt}
                    owner_edges = {
                        key(c["key"]) for c in candidates if c["key"]["owner"] in owners
                    }
                    audits.append(
                        dict(
                            **row,
                            split=split,
                            owners=sorted(owners),
                            owner_edges=len(owner_edges),
                            all_edges_of_one_body=len(owners) == 1
                            and gt == owner_edges,
                            pointer_atoms=sum(
                                p["span"]["end"] - p["span"]["start"] for p in ps
                            ),
                        )
                    )
                if (
                    n <= 96
                    and bank <= 5000
                    and (is_set or n <= 4)
                    and identity[1] not in historical
                ):
                    pool.append(row)
        pools[split] = pool
    chosen = {
        "train": choose(pools["train"], a.train_actions),
        "heldout": choose(pools["heldout"], a.heldout_actions),
    }
    # Retain exact historical cases when present in the canonical subset.
    stress = []
    for row in audits:
        if (
            row["identity"][1] in historical
            and row["action"] == historical[row["identity"][1]]
        ):
            stress.append(row)
    ids = {tuple(r["identity"]) for v in chosen.values() for r in v} | {
        tuple(r["identity"]) for r in stress
    }
    selected_rows = {}
    total_bytes = 0
    for identity in sorted(ids):
        r = records[identity]
        o = overlays[identity]
        name = hashlib.sha256(r["record_key"].encode()).hexdigest()[:16]
        dest = a.output / "records" / name
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "overlay.json").write_text(json.dumps(o))
        refs = {
            "native/" + k: v
            for k, v in r["assets"]["native_v2"].items()
            if k in ["record.json", "record.pack"]
        }
        refs.update(
            {f"images/view_{x['view_index']:02d}.png": x for x in r["assets"]["rgb"]}
        )
        refs["crs.json"] = r["assets"]["crs"]
        for path, ref in refs.items():
            dst = dest / path
            dst.parent.mkdir(exist_ok=True)
            if dst.exists():
                continue
            if "path" in ref and not path.startswith("images/"):
                dst.symlink_to(ref["path"])
            else:
                with reader.AssetReader(ref) as src, dst.open("wb") as out:
                    shutil.copyfileobj(src, out, 1024 * 1024)
                total_bytes += dst.stat().st_size
        # Manifest performs ordinary eight-view loading with no repeated corpus hash pass.
        from PIL import Image

        views = []
        for i in range(8):
            with Image.open(dest / f"images/view_{i:02d}.png") as im:
                w, h = im.size
            views.append(
                dict(
                    view_index=i,
                    source="canonical_render",
                    renderer_version="reused-certified-canonical",
                    width=w,
                    height=h,
                    locator=f"images/view_{i:02d}.png",
                )
            )
        (dest / "images.json").write_text(
            json.dumps(
                {
                    "format": "stage2-eight-view-images-v1",
                    "entries": [dict(corpus_identity=list(identity), views=views)],
                }
            )
        )
        native = json.loads((dest / "native/record.json").read_text())
        s = o["supervision"]
        selected_rows[identity] = dict(
            identity=list(identity),
            overlay=str(dest / "overlay.json"),
            native_record=str(dest / "native/record.json"),
            image_manifest=str(dest / "images.json"),
            image_source="canonical_render",
            actions=len(s["command"]["action_boundaries"]),
            pointers=len(s["pointer_targets"]),
            execution_id=s["execution"]["execution_id"],
            crs_sha256=o["source_crs_sha256"],
            record_pack_sha256=native["record_pack_sha256"],
            crs=str(dest / "crs.json"),
            source=r["source"],
            group_key=r["group_key"],
        )
    train_ids = {tuple(r["identity"]) for r in chosen["train"]}
    held_ids = {tuple(r["identity"]) for r in chosen["heldout"]} | {
        tuple(r["identity"]) for r in stress
    }
    assert not train_ids & held_ids
    assert not {selected_rows[k]["group_key"] for k in train_ids} & {
        selected_rows[k]["group_key"] for k in held_ids
    }
    selection = dict(
        schema="pointer-v06-b4-train2k-selection-v1",
        representation="pointer/0.3",
        supervision="0.6-causal-generative",
        grammar_vocabulary_sha256=s["grammar_vocabulary_sha256"],
        overlay_root=str(a.output),
        _overlay_root=str(a.output),
        _index_path=str(a.output / "selection.json"),
        selection_purpose="smoke",
        records=[selected_rows[k] for k in sorted(train_ids)],
        development_records=[selected_rows[k] for k in sorted(held_ids)],
        validation_records=[],
        test_records=[],
    )
    (a.output / "selection.json").write_text(json.dumps(selection, indent=2))
    result = dict(
        **chosen,
        stress=stress,
        examined_records=dict(examined),
        failures=failures,
        materialized_bytes=total_bytes,
        counts={
            k: dict(Counter(r["source"] + "/" + r["bucket"] for r in v))
            for k, v in chosen.items()
        },
        independent_records={
            k: len({tuple(r["identity"]) for r in v}) for k, v in chosen.items()
        },
        sampling="bounded metadata/EDGE-enriched; frequencies are sample only; no Test reads",
        missing_historical=[
            k
            for k, v in historical.items()
            if not any(r["identity"][1] == k for r in stress)
        ],
    )
    (a.output / "manifest.json").write_text(json.dumps(result, indent=2))
    (a.output / "set-audit.json").write_text(json.dumps(audits, indent=2))
    print(
        json.dumps(
            {
                k: v
                for k, v in result.items()
                if k not in ["train", "heldout", "stress"]
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
