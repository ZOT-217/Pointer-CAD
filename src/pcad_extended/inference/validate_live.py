"""Bounded live Native bridge check using fixed real tokens, not a learned rollout."""

import argparse
import json
from pathlib import Path
import torch
from pcad_extended.inference.rollout import rollout
from pcad_extended.networks.geometry_encoder import GeometryEncoder
from pcad_extended.candidates.native_inputs import key_string


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--record", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    record = json.loads(a.record.read_text())
    actions = iter([*record["actions"], record["end"]])

    class FixedTokens:
        def eval(self):
            pass

        def generate(self, inputs, snapshot, root, **kwargs):
            payload = next(actions)
            return payload["value_ids"], payload["pointer_values"], None

    state, bodies = rollout(
        FixedTokens(), {}, a.output, global_transform=record["normalization"]["global"]
    )
    encoder = GeometryEncoder().eval()
    counts = []
    with torch.no_grad():
        for path in sorted((a.output / "native").glob("state-*.json")):
            snapshot = json.loads(path.read_text())
            features = encoder(a.output / "native", snapshot)
            for bank in snapshot["candidate_banks"].values():
                for key in bank:
                    vector = features[key_string(key)]
                    if vector.shape != (128,) or not torch.isfinite(vector).all():
                        raise ValueError("invalid_candidate_embedding")
            counts.append(len(features))
    report = dict(
        record_key=record["record_key"],
        actions=state.step_index,
        result_bodies=bodies,
        candidate_counts=counts,
        all_live_candidates_encoded=True,
        learned_free_rollout=False,
    )
    (a.output / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report))


if __name__ == "__main__":
    main()
