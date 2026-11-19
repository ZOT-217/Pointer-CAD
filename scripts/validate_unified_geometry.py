"""Four original closure records + ordinary curves, unchanged source assets."""

import argparse, hashlib, json, subprocess
from pathlib import Path
from models.crs_pointercad.sketch_v2 import compile_overlay_v2, same_loop_endpoint


def read_asset(locator):
    if isinstance(locator, str):
        return Path(locator).read_bytes()
    with open(locator["archive"], "rb") as f:
        f.seek(locator["offset"])
        return f.read(locator["size"])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    complex = json.load(
        open(
            "/mnt/afs/L202500475/experiment/legacy-outputs/sketch-numeric-20261102/extension30/complex-probe/cohort.json"
        )
    )
    main = json.load(
        open(
            "/mnt/afs/L202500475/experiment/legacy-outputs/sketch-numeric-20261102/cohort.json"
        )
    )
    ordinary = next(r for r in main["train"] if "<arc>" in r["curves"])
    circle = next(r for r in main["train"] if "<circle>" in r["curves"])
    worker = subprocess.Popen(
        [
            "/root/miniconda/envs/cadquery2crs/bin/python",
            "-u",
            "scripts/unified_geometry_worker.py",
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=open(a.output / "worker-stderr.log", "w"),
        text=True,
    )
    results = []
    try:
        for row in complex["heldout"] + [ordinary, circle]:
            source = row["source"]
            raw = read_asset(source["original_overlay"])
            old = json.loads(raw)
            new = compile_overlay_v2(old)
            s = new["supervision"]
            before = old["supervision"]
            assert (
                old == json.loads(raw)
                and s["candidate_banks"] == before["candidate_banks"]
            )
            for x, y in zip(before["pointer_targets"], s["pointer_targets"]):
                assert (
                    x["target_candidate"] == y["target_candidate"]
                    and x["target_index"] == y["target_index"]
                )
                assert y["position"] == s["position_map"]["boundaries"][x["position"]]
            for x, y in zip(
                before["command"]["action_boundaries"],
                s["command"]["action_boundaries"],
            ):
                assert y["start"] == s["position_map"]["boundaries"][x["start"]]
                assert y["end"] == s["position_map"]["boundaries"][x["end"]]
            # Every original endpoint remains bit-for-bit in the topology sidecar.
            for v in s["vertex_topology"]:
                ds = [
                    d
                    for d in before["command"]["emission_descriptors"]
                    if d.get("category") == "numeric"
                    and d.get("json_path") in (v["path"] + ".x", v["path"] + ".y")
                ]
                assert [
                    float(before["command"]["tokens"][d["position"]]) for d in ds
                ] == v["value_si"]
            b = s["command"]["action_boundaries"][0]
            tokens = s["command"]["tokens"][b["start"] : b["end"]]
            worker.stdin.write(json.dumps(dict(tokens=tokens, execute=True)) + "\n")
            worker.stdin.flush()
            geometry = json.loads(worker.stdout.readline())
            geometry.pop("sampled_points_mm", None)
            record = dict(
                identity=row["identity"],
                source_sha256=hashlib.sha256(raw).hexdigest(),
                source_unchanged=raw == read_asset(source["original_overlay"]),
                pointer_mappings=len(s["pointer_targets"]),
                all_action_boundaries_remapped=True,
                candidate_banks_unchanged=True,
                original_endpoint_coordinates_preserved=True,
                geometry=geometry,
                loops=sorted({v["loop"] for v in s["vertex_topology"]}),
                nurbs=tokens.count("<nurbs>"),
            )
            results.append(record)
            print(json.dumps(record), flush=True)
            (a.output / "closure-and-geometry.json").write_text(
                json.dumps(results, indent=2)
            )
        assert all(
            r["geometry"].get("execution") and r["geometry"].get("face_execution")
            for r in results
        )
    finally:
        worker.stdin.close()
        worker.wait(timeout=30)


if __name__ == "__main__":
    main()
