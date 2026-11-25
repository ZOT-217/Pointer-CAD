"""Neural encoding for EDGE, FACE, BODY, PROFILE and SKETCH_REFERENCE."""

from contextlib import contextmanager
import torch
from torch import nn
from pcad_extended.candidates.native_inputs import key_string
from pcad_extended.candidates.native_inputs import NativeInputCache
from pcad_extended.networks.batchnorm import SurfaceInputBatchNorm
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
        if len(values) == 1:
            return self.curve(torch.cat((values, values), 0))[:1]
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
            face = (
                self.surface(torch.cat((faces, faces), 0))[:1]
                if len(faces) == 1
                else self.surface(faces)
            )
            edge = (
                self._curve(torch.cat((edges, edges), 0))
                if len(edges)
                else face.new_empty((0, 128))
            )
            if len(edges):
                edge = self.fuse(graph, edge)
            # Existing GNN BatchNorm needs two rows for a singleton graph.
            if len(faces) == 1:
                graph = dgl.batch([graph, graph])
                ge, gf = self.graph(
                    graph, torch.cat((face, face), 0), torch.cat((edge, edge), 0)
                )
                gf = gf[:1]
                ge = ge[: len(edge)]
            else:
                ge, gf = self.graph(graph, face, edge)
            ff = self.face_projection(torch.cat((face, gf), -1))
            ee = self.edge_projection(torch.cat((edge, ge), -1))[: len(edges)]
            for k, v in zip(meta["keys"][0], ff):
                embeddings[key_string(k)] = v
            for k, v in zip(meta["keys"][1], ee):
                embeddings[key_string(k)] = v
            if len(loose):
                ll = self._curve(loose)
                context = gf.mean(0).expand(len(ll), -1)
                for k, v in zip(
                    meta["keys"][2], self.edge_projection(torch.cat((ll, context), -1))
                ):
                    embeddings[key_string(k)] = v
            # Complete 128D Face/GNN vectors, no 128→64 slicing.
            embeddings[("BODY", owner["owner"], 0)] = self.body_projection(
                torch.cat((ff.mean(0), ff.max(0).values))
            )
        if snapshot["profiles"] or snapshot["references"]:
            names = prepared.declared_names
            curve_embeddings = (
                self._curve(self._tensor(prepared.declared_curves)) if names else None
            )
            curves = dict(zip(names, curve_embeddings)) if names else {}
            for pid, p in snapshot["profiles"].items():
                loops = []
                for l in p["loops"]:
                    pooled = torch.stack([curves[n] for n in l["curves"]]).mean(0)
                    loops.append(
                        self.loop_projection(
                            torch.cat((pooled, self._tensor([float(l["outer"])])))
                        )
                    )
                embeddings[("PROFILE", pid, 0)] = self.profile_projection(
                    torch.cat((torch.stack(loops).mean(0), self._tensor(p["frame"])))
                )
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
                embeddings[("SKETCH_REFERENCE", rid, 0)] = v
        return embeddings
