"""Receipts only for metadata-audited TwoDistances prefixes missing incidence."""

import argparse, hashlib, json, tempfile, time
from pathlib import Path
from mixed500k_asset_reader import read_json, read_bytes, open_native
from prepare_unified_pointer_topology import (
    state_from_prefix,
    adjacent_face_keys,
    _plain,
    RefKind,
)


def prepare(row, action, output, reuse_root=None):
    started = time.monotonic()
    overlay = read_json(row["assets"]["existing_bplus"])
    s = overlay["supervision"]
    pack_hash = dict(overlay["evidence"]["anchor"]["files"])["record.pack"]
    raw = read_bytes(row["assets"]["crs"])
    crs_hash = hashlib.sha256(raw).hexdigest()
    dest = output / row["identity"][0] / row["identity"][1] / f"step-{action:06d}.json"
    reuse = (
        Path(reuse_root) / row["identity"][0] / row["identity"][1] / dest.name
        if reuse_root
        else dest
    )
    source_receipt = dest if dest.exists() else reuse
    if source_receipt.exists():
        old = json.loads(source_receipt.read_text())
        if (
            old["source_pack_sha256"] != pack_hash
            or old["source_crs_sha256"] != crs_hash
            or old["identity"] != row["identity"]
            or old["execution_id"] != s["execution"]["execution_id"]
        ):
            raise ValueError("existing receipt binding differs")
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(old, indent=2))
        return old
    with open_native(row) as pack:
        source = json.loads(pack.read(f"step-{action:06d}/state.json"))
        view = json.loads(pack.read(f"step-{action:06d}/view.json"))
        loose = [
            key
            for owner in view["owners"]
            for key in json.loads(pack.read(f"payloads/{owner['block']}.json"))["keys"][
                2
            ]
        ]
    with tempfile.TemporaryDirectory(prefix="exact-prefix-") as tmp:
        path = Path(tmp) / "source.json"
        path.write_bytes(raw)
        state = state_from_prefix(path, action)
    keytuple = lambda key: (key["kind"], key["owner"], key["local_index"])
    for kind in (RefKind.EDGE, RefKind.FACE):
        current = {
            keytuple(_plain(c.key)): _plain(c.geometry)
            for c in state.candidates(kind, include_historical=True)
        }
        expected = {
            keytuple(c["key"]): c["geometry"] for c in source["candidates"][kind.value]
        }
        if current != expected:
            raise ValueError(
                f"replayed {kind.value} keys/geometries differ from certified source"
            )
    entries = []
    unresolved = []
    for edge in loose:
        try:
            entries.append({"edge": edge, "faces": adjacent_face_keys(state, edge)})
        except ValueError as e:
            unresolved.append({"edge": edge, "error": str(e)})
    receipt = {
        "format": "unified-pointer-exact-incidence-v1",
        "identity": row["identity"],
        "record_key": row["record_key"],
        "action_index": action,
        "execution_id": s["execution"]["execution_id"],
        "source_crs_sha256": crs_hash,
        "source_pack_sha256": pack_hash,
        "method": "committed-prefix OCC ancestors + unique isSame FACE -> source CandidateKey; full EDGE/FACE key+geometry equality",
        "entries": entries,
        "unresolved": unresolved,
        "seconds": time.monotonic() - started,
    }
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(receipt, indent=2))
    return receipt


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--metadata", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--reuse-root", type=Path)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    jobs = {
        r["record_key"]: r
        for r in map(
            json.loads, (a.metadata / "records.jsonl").read_text().splitlines()
        )
        if any(x["missing_edges"] for x in r.get("paired", []))
    }
    rows = {
        r["record_key"]: r
        for split in ("train", "val", "test")
        for r in map(
            json.loads, open(f"/mnt/aoss/mixed500k-v3/indexes/{split}_records.jsonl")
        )
        if r["record_key"] in jobs
    }
    results = []
    for k, m in jobs.items():
        for pair in m["paired"]:
            if not pair["missing_edges"]:
                continue
            result = {"record_key": k, "action": pair["action"]}
            try:
                receipt = prepare(rows[k], pair["action"], a.output, a.reuse_root)
                adj = {
                    json.dumps(e["edge"], sort_keys=True): e["faces"]
                    for e in receipt["entries"]
                }
                # GT FACE is used ONLY to validate the independently built receipt.
                checks = [
                    e in pair["missing_edges"]
                    and f in adj.get(json.dumps(e, sort_keys=True), [])
                    for e, f in zip(pair["edges"], pair["faces"])
                    if e in pair["missing_edges"]
                ]
                result.update(
                    success=all(checks),
                    resolved_selected_edges=sum(checks),
                    missing_selected_edges=len(checks) - sum(checks),
                    resolved_loose_edges=len(receipt["entries"]),
                    unresolved_loose_edges=len(receipt["unresolved"]),
                )
            except Exception as e:
                result.update(success=False, error=repr(e))
            results.append(result)
            (a.output / "coverage.json").write_text(json.dumps(results, indent=2))
            print(json.dumps(result), flush=True)
    if any(not r["success"] for r in results):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
