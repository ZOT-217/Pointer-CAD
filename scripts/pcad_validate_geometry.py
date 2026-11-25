"""Small Native/frame fidelity check against the decoded committed geometry."""

import argparse, io, json
from pathlib import Path
import numpy as np
import cadquery as cq
from scripts.mixed500k_asset_reader import read_json, open_native
from pcad_extended.normalization import normalize
from cadquery2crs.crs.pruning import prune
from pcad_extended.pruning import remap_bindings
from pcad_extended.build.admission import require_active_results
from pcad_extended.encoder import Encoder
from pcad_extended.grammar import encode
from pcad_extended.runtime import State, execute
from pcad_extended.native import transform_arrays


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--record", type=int, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    row = json.loads(a.manifest.read_text().splitlines()[a.record])
    doc, pruning = prune(read_json(row["assets"]["crs"]))
    require_active_results(doc)
    normalized, metadata = normalize(doc)
    b = read_json(row["assets"]["native_v2"]["execution_bindings.json"])
    encoder = Encoder(normalized, metadata, remap_bindings(b, pruning))
    state = State(global_transform=metadata["global"])
    checks = []
    max_distance = 0.0
    with open_native(row) as archive:
        for step, entry in enumerate(doc["sequence"]):
            source_step = pruning["source_steps"][step]
            source = json.loads(archive.read(f"step-{source_step:06d}/state.json"))
            view = json.loads(archive.read(f"step-{source_step:06d}/view.json"))
            for owner in view["owners"]:
                derived_owner = pruning["id_map"].get(owner["owner"])
                if derived_owner not in state.context.bodies:
                    continue
                block = owner["block"]
                info = json.loads(archive.read(f"payloads/{block}.json"))
                with np.load(io.BytesIO(archive.read(f"payloads/{block}.npz"))) as z:
                    arrays = {n: z[n] for n in z.files}
                arrays, _ = transform_arrays(arrays, info, source, metadata["global"])
                shape = state.context.bodies[derived_owner]
                features = arrays["face_features"]
                distances = []
                sampled = []
                for face in features:
                    valid = face[..., :3][face[..., 7] > 0]
                    for index in np.linspace(
                        0, len(valid) - 1, min(3, len(valid)), dtype=int
                    ):
                        sampled.append(valid[index])
                faces = shape.Faces()
                for point in sampled:
                    v = cq.Vertex.makeVertex(*(point * 1000))
                    distances.append(min(f.distance(v) for f in faces) / 1000)
                maximum = max(distances, default=0.0)
                max_distance = max(max_distance, maximum)
                checks.append(
                    dict(
                        step=step,
                        owner=owner["owner"],
                        sampled_points=len(distances),
                        max_surface_distance_normalized=maximum,
                    )
                )
            payload, _ = encode(encoder.action(entry["feature"]))
            state, _ = execute(
                payload["value_ids"],
                {e["position"]: e["key"] for e in payload["pointer_targets"]},
                state,
            )
            expected_count = sum(
                len(doc["features"][e["feature"]].get("body_outputs", []))
                for e in doc["sequence"][: step + 1]
            )
            if len(state.context.bodies) != expected_count:
                raise ValueError("quantization_changed_body_count")
    terminal, _ = encode(terminal=True)
    _, selected = execute(terminal["value_ids"], {}, state, terminal=True)
    if set(selected) != set(pruning["derived_result_bodies"]):
        raise ValueError("final_live_mismatch")
    report = dict(
        record_key=row["record_key"],
        normalization=metadata,
        checks=checks,
        max_surface_distance_normalized=max_distance,
        final_live_bodies=selected,
        pruning=pruning,
        source_rgb_reused=len(row["assets"]["rgb"]),
        pointcloud_read=False,
    )
    a.output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report))


if __name__ == "__main__":
    main()
