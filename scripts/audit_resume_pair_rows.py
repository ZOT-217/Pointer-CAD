import json
from pathlib import Path
from models.crs_pointercad.native_v06 import CertifiedPointerV06Corpus
from models.crs_pointercad.brep_bridge import FrozenCandidateKey

O = Path("/mnt/afs/L202500475/experiment/pre500k-final-validation-resume-20261103")
sel = json.load(open(O / "cohort/paired-real/selection.json"))
jobs = json.load(open(O / "experiment/paired-gpu-fixed/results.json"))
rows = []
corpus = CertifiedPointerV06Corpus(sel, split="train")
try:
    for job in jobs:
        key = tuple(job["identity"])
        state, brep = corpus.state_for(key, job["action"])
        adj = {
            e: {brep.face_keys[i] for i in ij}
            for e, ij in zip(brep.edge_keys, brep.face_adjacency)
        }
        s = corpus.records[key].supervision
        ts = [t for t in s["pointer_targets"] if t["action_index"] == job["action"]]
        pred = job["predicted_prefix"]
        pairs = []
        for i in range(0, len(ts), 2):
            e, f = [
                FrozenCandidateKey.from_dict(t["target_candidate"])
                for t in ts[i : i + 2]
            ]
            pe, pf = [
                FrozenCandidateKey.from_dict(t["target_candidate"])
                for t in pred[i : i + 2]
            ]
            if e in adj:
                assert f in adj[e]
            else:
                assert e in brep.loose_edge_keys
            pairs.append(
                dict(
                    unit=i // 2,
                    GT_incident=(f in adj[e]) if e in adj else None,
                    predicted_incident=(pf in adj[pe]) if pe in adj else None,
                    predicted_same_owner=pe.owner == pf.owner,
                    exact_pair=pe == e and pf == f,
                    edge_exact=pe == e,
                    face_exact=pf == f,
                    graph_edge_row=brep.edge_keys.index(e)
                    if e in brep.edge_keys
                    else None,
                    loose_edge_row=brep.loose_edge_keys.index(e)
                    if e in brep.loose_edge_keys
                    else None,
                    graph_face_row=brep.face_keys.index(f),
                )
            )
        rows.append(
            dict(
                identity=job["identity"],
                action=job["action"],
                pairs=pairs,
                full_EDGE_keys=len(
                    state.certified_snapshot.candidates("EDGE", include_historical=True)
                ),
                graph_EDGE_rows=len(brep.edge_keys),
                graph_FACE_rows=len(brep.face_keys),
            )
        )
finally:
    corpus.close()
(O / "experiment/paired-graph-alignment.json").write_text(json.dumps(rows, indent=2))
print(
    json.dumps(
        dict(
            pairs=sum(len(r["pairs"]) for r in rows),
            GT_incident=sum(p["GT_incident"] is True for r in rows for p in r["pairs"]),
            predicted_incident=sum(
                p["predicted_incident"] is True for r in rows for p in r["pairs"]
            ),
            exact_pairs=sum(p["exact_pair"] for r in rows for p in r["pairs"]),
        )
    )
)
