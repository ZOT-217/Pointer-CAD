"""Add known historical failures and retain independent canonical extreme banks."""

import argparse, json
from pathlib import Path
from collections import Counter
from models.crs_pointercad.selection import selection_role


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cohort", type=Path, required=True)
    p.add_argument("--historical-selection", type=Path, required=True)
    a = p.parse_args()
    s = json.loads((a.cohort / "selection.json").read_text())
    m = json.loads((a.cohort / "manifest.json").read_text())
    old = json.loads(a.historical_selection.read_text())
    root = Path(old["overlay_root"])
    known = {
        "sample-52520": 88,
        "sample-67380": 104,
        "sample-11628": 5,
        "sample-37960": 33,
        "sample-70647": 97,
        "sample-23003": 3,
    }
    if m.get("stress_supplement"):
        raise ValueError("cohort already extended")
    for field in ["records", "development_records"]:
        for original in old[field]:
            name = original["identity"][1]
            if name not in known:
                continue
            r = dict(original)
            r["overlay"] = str(root / r["overlay"])
            r["source"] = "zero2cad"
            r["group_key"] = "zero2cad:" + r["physical_source"]["uuid"]
            sup = json.loads(Path(r["overlay"]).read_text())["supervision"]
            act = known[name]
            ps = [x for x in sup["pointer_targets"] if x["action_index"] == act]
            b = next(
                b
                for b in sup["command"]["action_boundaries"]
                if b["action_index"] == act
            )
            row = dict(
                identity=r["identity"],
                source="zero2cad",
                action=act,
                slots=len(ps),
                bank=max(
                    len(sup["candidate_banks"][p["candidate_bank"]]["candidates"])
                    for p in ps
                ),
                operation=sup["command"]["tokens"][b["start"]],
                record_key=r["sample_key"],
            )
            row["bucket"] = (
                ("long" if len(ps) >= 32 else "medium")
                + "/"
                + (
                    "extreme"
                    if row["bank"] > 5000
                    else "large"
                    if row["bank"] > 128
                    else "medium"
                )
            )
            if name in ["sample-70647", "sample-23003"]:
                s["records"].append(r)
                m["train"].append(row)
            else:
                s["development_records"].append(r)
                m["stress"].append(
                    dict(row, historical_stress=True, split="stress_only")
                )
    audits = json.loads((a.cohort / "set-audit.json").read_text())
    extra = [r for r in audits if r["bank"] > 5000 and r["slots"] >= 24]
    extra_ids = {tuple(r["identity"]) for r in extra}
    moved = [r for r in s["records"] if tuple(r["identity"]) in extra_ids]
    s["records"] = [r for r in s["records"] if tuple(r["identity"]) not in extra_ids]
    s["development_records"].extend(moved)
    m["train"] = [r for r in m["train"] if tuple(r["identity"]) not in extra_ids]
    for r in extra:
        m["stress"].append(dict(r, split="stress_only", historical_stress=False))
    # Include the independent held-out long list at full bank/cardinality.
    heldlong = next(r for r in extra if r["identity"][1] == "sample-09170")
    if not any(
        r["identity"] == heldlong["identity"] and r["action"] == heldlong["action"]
        for r in m["heldout"]
    ):
        m["heldout"].append(heldlong)
    s["_overlay_root"] = s["overlay_root"] = "/mnt/afs/L202500475"
    train = {tuple(r["identity"]) for r in s["records"]}
    held = {tuple(r["identity"]) for r in s["development_records"]}
    assert not train & held
    assert not {r["group_key"] for r in s["records"]} & {
        r["group_key"] for r in s["development_records"]
    }
    m["counts"] = {
        k: dict(Counter(r["source"] + "/" + r["bucket"] for r in m[k]))
        for k in ["train", "heldout", "stress"]
    }
    m["independent_records"] = {
        k: len({tuple(r["identity"]) for r in m[k]})
        for k in ["train", "heldout", "stress"]
    }
    m["missing_historical"] = [
        n
        for n in list(known)[:4]
        if not any(r["identity"][1] == n for r in m["stress"])
    ]
    m["stress_supplement"] = str(a.historical_selection)
    (a.cohort / "selection.json").write_text(json.dumps(s, indent=2))
    (a.cohort / "manifest.json").write_text(json.dumps(m, indent=2))
    print(
        json.dumps(
            {
                "actions": {k: len(m[k]) for k in ["train", "heldout", "stress"]},
                "records": m["independent_records"],
                "missing_historical": m["missing_historical"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
