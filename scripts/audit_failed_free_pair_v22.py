import json
from pathlib import Path
from models.crs_pointercad.native_v06 import CertifiedPointerV06Corpus
from models.crs_pointercad.brep_bridge import FrozenCandidateKey

R = Path("/mnt/afs/L202500475/experiment/sketch-v22-pointer-topology-repair-20261103")
sel = json.load(open(R / "cohort/selection.json"))
row = next(r for r in sel["records"] if r["identity"][1] == "sample-09933")
corpus = CertifiedPointerV06Corpus(dict(sel, records=[row]), split="train")
result = []
try:
    state, brep = corpus.state_for(tuple(row["identity"]), 12)
    adj = {
        e: {brep.face_keys[j] for j in ii}
        for e, ii in zip(brep.edge_keys, brep.face_adjacency)
    }
    t = json.load(
        open(
            R
            / "experiment/generation-joint60/multi-action-NURBS-C/generation-trace.json"
        )
    )
    ps = t["actions"][0]["pointers"]
    for i in range(0, len(ps), 2):
        e, f = [FrozenCandidateKey.from_dict(p["key"]) for p in ps[i : i + 2]]
        inc = adj.get(e)
        result.append(
            dict(
                edge=str(e),
                face=str(f),
                incidence_known=bool(inc),
                loose=e in brep.loose_edge_keys,
                incident=f in inc if inc else None,
                incident_faces=[str(x) for x in inc] if inc else [],
                distinct_incident_faces=len(inc) if inc else None,
            )
        )
finally:
    corpus.close()
(R / "metrics/failed-free-pair-native-audit.json").write_text(
    json.dumps(result, indent=2)
)
print(json.dumps(result, indent=2))
