"""Canonical CRS metadata and only TwoDistances Native prefixes; no OCC replay."""

import argparse, json, time
from pathlib import Path
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from mixed500k_asset_reader import read_json, open_native


def walk(x):
    if isinstance(x, dict):
        yield x
        for v in x.values():
            yield from walk(v)
    elif isinstance(x, list):
        for v in x:
            yield from walk(v)


def key(k):
    return (k["kind"], k["owner"], k["local_index"])


def inspect(row):
    out = {
        "record_key": row["record_key"],
        "identity": row["identity"],
        "split": row["split"],
        "source": row["source"],
    }
    try:
        raw = read_json(row["assets"]["crs"])
        curves = []
        paired = []
        for ai, step in enumerate(raw["sequence"]):
            f = raw["features"][step["feature"]]
            for c in walk(f):
                if c.get("type") == "NurbsCurve3D":
                    curves.append(
                        {
                            "action": ai,
                            "periodic": c.get("is_periodic", c.get("periodic", False)),
                            "nonunit_weights": any(
                                abs(w - 1) > 1e-12 for w in c.get("weights", [])
                            ),
                            "distinct_knots": len(set(c["knots"])),
                            "poles": len(c["control_points"]),
                            "degree": c["degree"],
                        }
                    )
            if f.get("chamfer_type") == "TwoDistancesChamferType":
                paired.append(ai)
        out["nurbs"] = curves
        out["paired"] = []
        if paired:
            overlay = read_json(row["assets"]["existing_bplus"])
            s = overlay["supervision"]
            with open_native(row) as pack:
                for ai in paired:
                    view = json.loads(pack.read(f"step-{ai:06d}/view.json"))
                    adj = {}
                    loose = []
                    for owner in view["owners"]:
                        block = json.loads(pack.read(f"payloads/{owner['block']}.json"))
                        faces, edges, ls = block["keys"]
                        loose.extend(ls)
                        for edge, indices in zip(edges, block["face_adjacency"]):
                            adj[key(edge)] = [faces[i] for i in indices]
                    targets = [
                        t
                        for t in s["pointer_targets"]
                        if t["action_index"] == ai and t["kind"] in ("EDGE", "FACE")
                    ]
                    edges = [
                        t["target_candidate"] for t in targets if t["kind"] == "EDGE"
                    ]
                    faces = [
                        t["target_candidate"] for t in targets if t["kind"] == "FACE"
                    ]
                    missing = [e for e in edges if key(e) not in adj]
                    invalid = [
                        {"edge": e, "face": f}
                        for e, f in zip(edges, faces)
                        if key(e) in adj and f not in adj[key(e)]
                    ]
                    out["paired"].append(
                        {
                            "action": ai,
                            "edges": edges,
                            "faces": faces,
                            "missing_edges": missing,
                            "invalid_graph_pairs": invalid,
                            "loose_edges": len(loose),
                            "graph_edges": len(adj),
                        }
                    )
        return out
    except Exception as e:
        out["error"] = repr(e)
        return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    rows = [
        json.loads(l)
        for split in ("train", "val", "test")
        for l in open(f"/mnt/aoss/mixed500k-v3/indexes/{split}_records.jsonl")
    ]
    start = time.monotonic()
    counts = Counter()
    maxknots = 0
    with (
        ProcessPoolExecutor(a.workers) as pool,
        (a.output / "records.jsonl").open("w") as f,
    ):
        for r in pool.map(inspect, rows, chunksize=8):
            counts["records"] += 1
            if "error" in r:
                counts["errors"] += 1
            cs = r.get("nurbs", [])
            ps = r.get("paired", [])
            counts["nurbs_records"] += bool(cs)
            counts["nurbs_curves"] += len(cs)
            counts["periodic"] += sum(bool(c["periodic"]) for c in cs)
            counts["nonunit"] += sum(c["nonunit_weights"] for c in cs)
            maxknots = max([maxknots] + [c["distinct_knots"] for c in cs])
            counts["paired_records"] += bool(ps)
            counts["paired_actions"] += len(ps)
            counts["pairs"] += sum(len(p["edges"]) for p in ps)
            counts["affected_prefixes"] += sum(bool(p["missing_edges"]) for p in ps)
            counts["missing_selected_edges"] += sum(len(p["missing_edges"]) for p in ps)
            counts["invalid_graph_pairs"] += sum(
                len(p["invalid_graph_pairs"]) for p in ps
            )
            f.write(json.dumps(r) + "\n")
            f.flush()
            if counts["records"] % 1000 == 0:
                print(dict(counts), flush=True)
    report = {
        **counts,
        "max_distinct_knots": maxknots,
        "seconds": time.monotonic() - start,
    }
    (a.output / "report.json").write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == "__main__":
    main()
