"""Neural encoding for EDGE, FACE, BODY, PROFILE and SKETCH_REFERENCE."""

from contextlib import contextmanager
import torch
from torch import nn
from pcad_extended.candidates.native_inputs import key_string
from pcad_extended.candidates.native_inputs import NativeInputCache
from pcad_extended.networks.batchnorm import SurfaceInputBatchNorm
from pcad_extended.networks.spatial import body_attributes, curve_attributes
from pcad_extended.representation.grammar import BANK_KINDS


@contextmanager
def restore_native_buffers(module):
    # Retain the original BN buffers during checkpoint recomputation.
    saved = {name: value.detach().clone() for name, value in module.named_buffers()}
    try:
        yield
    finally:
        with torch.no_grad():
            for name, value in module.named_buffers():
                value.copy_(saved[name])


class GeometryEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        from pcad_extended.networks.brep import (
            UVNetSurfaceEncoder,
            UVNetCurveEncoder,
            UVNetGraphEncoder,
            Fuse,
        )

        self.surface = UVNetSurfaceEncoder(8, 128)
        self.curve = UVNetCurveEncoder(12, 128)
        # Same BN equation/affine parameters; wide statistics prevent finite
        # Native curvature outliers from overflowing variance accumulation.
        self.surface.conv1[1] = SurfaceInputBatchNorm(64)
        self.fuse = Fuse(128)
        self.graph = UVNetGraphEncoder(128, 128, self.fuse, 128)
        self.face_projection = nn.Linear(256, 128)
        self.edge_projection = nn.Linear(256, 128)
        self.body_projection = nn.Linear(256, 128)
        self.loop_projection = nn.Sequential(nn.Linear(129, 128), nn.GELU())
        self.profile_projection = nn.Linear(140, 128)
        self.parameter_encoder = nn.Sequential(
            nn.Linear(12, 128), nn.GELU(), nn.Linear(128, 128)
        )
        self.reference_type = nn.Embedding(3, 128)
        self.role_projection = nn.Linear(3, 128, bias=False)
        self.input_cache = NativeInputCache()

    def _tensor(self, value):
        return torch.as_tensor(
            value, device=self.body_projection.weight.device, dtype=torch.float32
        )

    def _curve(self, values):
        return self.curve(values)

    def parameters_embedding(self, values, kind=0, roles=()):
        if len(values) > 12:
            raise ValueError("parameter_arity")
        padded = self._tensor([*values, *([0.0] * (12 - len(values)))])
        flags = self._tensor(
            [
                float(role in roles)
                for role in ("construction", "feature_input", "projected")
            ]
        )
        return (
            self.parameter_encoder(padded)
            + self.reference_type.weight[kind]
            + self.role_projection(flags)
        )

    def prepare(self, root, snapshot):
        if snapshot.get("parameter_candidates"):
            raise ValueError("legacy_datum_snapshot_requires_strict_reencoding")
        for kind, bank in snapshot.get("candidate_banks", {}).items():
            if kind not in BANK_KINDS or any(k["kind"] != kind for k in bank):
                raise ValueError("strict_typed_candidate_bank_required")
        return self.input_cache.prepare(root, snapshot)

    def forward(self, root, snapshot, *, prepared=None):
        import dgl

        prepared = self.prepare(root, snapshot) if prepared is None else prepared
        spatial = getattr(self, "spatial", None)
        embeddings = {}
        for owner, raw in zip(snapshot["owners"], prepared.owners):
            meta = raw.metadata
            faces = self._tensor(raw.faces)
            edges = self._tensor(raw.edges)
            loose = self._tensor(raw.loose)
            if not len(faces):
                raise ValueError("body_without_face_features")
            graph = dgl.graph(
                (raw.src, raw.dst), num_nodes=len(faces), device=faces.device
            )
            face = self.surface(faces)
            if len(edges):
                # One physical edge has two directed arcs, not two BN samples.
                if len(edges) == 1:
                    edge = self._curve(edges).expand(2, -1)
                else:
                    edge = self._curve(torch.cat((edges, edges), 0))
                edge = self.fuse(graph, edge)
            else:
                edge = face.new_empty((0, 128))
            ge, gf = self.graph(graph, face, edge)
            ff = self.face_projection(torch.cat((face, gf), -1))
            ee = self.edge_projection(torch.cat((edge, ge), -1))[: len(edges)]
            body = self.body_projection(torch.cat((ff.mean(0), ff.max(0).values)))
            if len(loose):
                ll = self._curve(loose)
                context = gf.mean(0).expand(len(ll), -1)
                ee = torch.cat((ee, self.edge_projection(torch.cat((ll, context), -1))))
            if spatial is not None:
                fa, ea, ba = body_attributes(faces, edges, loose)
                ff = spatial("FACE", ff, fa)
                if ea is not None:
                    ee = spatial("EDGE", ee, ea)
                body = spatial("BODY", body, ba[0])
            for k, v in zip(meta["keys"][0], ff, strict=True):
                embeddings[key_string(k)] = v
            for k, v in zip(meta["keys"][1] + meta["keys"][2], ee, strict=True):
                embeddings[key_string(k)] = v
            embeddings[("BODY", owner["owner"], 0)] = body
        if snapshot["profiles"] or snapshot["references"]:
            names = prepared.declared_names
            samples = self._tensor(prepared.declared_curves) if names else None
            raw = dict(zip(names, samples)) if names else {}
            curves = {}
            if spatial is not None:
                # Later sketches must not change the normalization of earlier ones.
                for group in snapshot["sketch_groups"]:
                    group_names = []
                    for owner_id in group:
                        if owner_id in snapshot["profiles"]:
                            for loop in snapshot["profiles"][owner_id]["loops"]:
                                group_names.extend(loop["curves"])
                        elif owner_id in raw:
                            group_names.append(owner_id)
                    if group_names:
                        features = self._curve(
                            torch.stack([raw[k] for k in group_names])
                        )
                        curves.update(zip(group_names, features))
            elif names:
                curves = dict(zip(names, self._curve(samples)))
            for pid, p in snapshot["profiles"].items():
                loops = []
                for loop in p["loops"]:
                    pooled = torch.stack([curves[n] for n in loop["curves"]]).mean(0)
                    loops.append(
                        self.loop_projection(
                            torch.cat((pooled, self._tensor([float(loop["outer"])])))
                        )
                    )
                if spatial is None:
                    feature = self.profile_projection(
                        torch.cat(
                            (torch.stack(loops).mean(0), self._tensor(p["frame"]))
                        )
                    )
                else:
                    points = torch.cat(
                        [
                            raw[name][:, :3]
                            for loop in p["loops"]
                            for name in loop["curves"]
                        ]
                    )
                    feature = spatial.profile(loops, p, points)
                embeddings[("PROFILE", pid, 0)] = feature
            for rid, r in snapshot["references"].items():
                if "curve" in r:
                    v = (
                        curves[r["curve"]]
                        + self.reference_type.weight[2]
                        + self.role_projection(
                            self._tensor(
                                [
                                    float(k in r["roles"])
                                    for k in (
                                        "construction",
                                        "feature_input",
                                        "projected",
                                    )
                                ]
                            )
                        )
                    )
                else:
                    v = self.parameters_embedding(
                        r["parameters"], 0 if r["type"] == "Point3D" else 1, r["roles"]
                    )
                if spatial is not None:
                    attrs = (
                        curve_attributes(raw[r["curve"]][None])[0]
                        if "curve" in r
                        else self._tensor(r["parameters"])
                    )
                    v = spatial.reference(r, v, attrs)
                embeddings[("SKETCH_REFERENCE", rid, 0)] = v
        return embeddings
