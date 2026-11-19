import json, collections, sys, importlib.util
from pathlib import Path

W = Path("/mnt/afs/L202500475/outputs/data/releases/mixed500k-v3")
out = Path(
    "/mnt/afs/L202500475/experiment/pre500k-final-validation-resume-20261103/experiments/pair-search-more.jsonl"
)
spec = importlib.util.spec_from_file_location("reader", W / "package/reader.py")
reader = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reader)
counts = collections.Counter()
tested = 0
found = []
seen = {
    json.loads(x)["identity"][1]
    for x in Path(
        "/mnt/afs/L202500475/experiment/pre500k-final-validation-resume-20261103/experiments/pair-search-all.jsonl"
    ).open()
}
for line in (W / "indexes/train_records.jsonl").open():
    r = json.loads(line)
    if not r["operation_histogram"].get("ChamferFeature") or r["identity"][1] in seen:
        continue
    source = r["source"]
    if counts[source] >= 1200:
        continue
    if len(counts) >= 3 and all(
        counts[x] >= 1200 for x in ("zero2cad", "cadquarry", "cadevolve")
    ):
        break
    tested += 1
    counts[source] += 1
    try:
        c = reader.read_json(r["assets"]["crs"])
        feats = [
            (k, v.get("chamfer_type"))
            for k, v in c["features"].items()
            if v.get("type") == "ChamferFeature"
        ]
        row = {"identity": r["identity"], "types": feats}
        with out.open("a") as f:
            f.write(json.dumps(row) + "\n")
        if any("Two" in (v or "") for _, v in feats):
            found.append(r)
    except Exception as e:
        pass
print(
    json.dumps(
        {
            "tested": tested,
            "per_source": counts,
            "types": dict(
                collections.Counter(
                    v for x in Path(out).open() for v in json.loads(x)["types"] if v
                )
            ),
            "found": len(found),
            "ids": [r["identity"] for r in found[:10]],
        }
    )
)
