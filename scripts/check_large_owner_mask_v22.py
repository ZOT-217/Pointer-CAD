"""Check the final prefix-owner rule against saved full-bank CandidateKeys."""

import json, re
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from models.crs_pointercad.brep_bridge import FrozenCandidateKey
from models.crs_pointercad.selection import SelectionState, selection_role

R = Path("/mnt/afs/L202500475/experiment/sketch-v22-pointer-topology-repair-20261103")
D = R / "experiment/large-bank-P1-02"
rows = json.load(open(D / "candidate-keys.json"))
keys = []
for r in rows:
    m = re.fullmatch(
        r"FrozenCandidateKey\(kind='(\w+)', owner='(\w+)', local_index=(\d+)\)",
        r["key"],
    )
    assert m
    keys.append(FrozenCandidateKey(m[1], m[2], int(m[3])))


class Bank:
    def __len__(self):
        return len(keys)

    def __iter__(self):
        return iter(SimpleNamespace(external_key=k) for k in keys)

    def index_to_external(self, i):
        return keys[i]


s = SelectionState(topology={})
b = Bank()
targets = np.load(D / "full-bank-evidence.npz")["targets"]
sizes = []
for i, target in enumerate(targets):
    role = selection_role("ChamferFeature", f"input_entities.edges[{i}]", "EDGE", 104)
    mask = s.valid_mask(b, role)
    assert mask[int(target)]
    sizes.append(int(mask.sum()))
    s.observe(b, role, int(target), enforce=True)
result = dict(
    candidate_rows_preserved=len(keys),
    GT_slots=len(targets),
    all_GT_eligible=True,
    first_eligible=sizes[0],
    after_first_eligible=sizes[1],
    last_eligible=sizes[-1],
    rule="first EDGE any historical/current owner; subsequent EDGE same prefix owner, no-repeat; no future GT mask",
)
(R / "metrics/large-owner-mask.json").write_text(json.dumps(result, indent=2))
print(json.dumps(result))
