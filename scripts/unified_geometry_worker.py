"""JSON-lines grammar/geometry diagnostic worker, no production CAD rebuild."""

import json
from pathlib import Path
import sys
import math

sys.path.insert(0, "/mnt/afs/L202500475/CAD-MLLM-Pipeline/src")
from sketch_v2_grammar import CausalSketchGrammarV2
from cadquery2crs.representation.bindings_v02 import CausalBindingsV02
from cadquery2crs.crs.geometry.profiles import profile_wires
from pointer_v06_cad_worker import empty_state, lower_action_v03, execute_action_v03


def endpoint(curve, end=False):
    if curve["type"] in ("Line3D", "Arc3D"):
        return curve["end_point" if end else "start_point"]
    if curve["type"] == "Polyline3D":
        return curve["points"][-1 if end else 0]
    if curve["type"] == "NurbsCurve3D" and not curve.get("is_periodic", False):
        return curve["control_points"][-1 if end else 0]
    return None


def handle(req):
    grammar = CausalSketchGrammarV2(CausalBindingsV02("sketch-numeric-diagnostic"))
    grammar.tokens = req["tokens"]
    status = grammar._status(tuple(grammar.tokens))
    if req.get("execute"):
        if len(status.complete_actions) != 1:
            return dict(
                terminated=False, execution=False, error="not one complete action"
            )
        state = empty_state()
        feature, selections = lower_action_v03(status.complete_actions[0], state, {})
        gaps = []
        unsupported = 0
        for profile in feature["profiles"].values():
            for loop in profile["loops"]:
                curves = loop["profile_curves"]
                for c, n in zip(curves, curves[1:] + curves[:1]):
                    a, b = endpoint(c, True), endpoint(n)
                    if a is not None and b is not None:
                        gaps.append(
                            math.sqrt(sum((a[k] - b[k]) ** 2 for k in ("x", "y", "z")))
                        )
                    elif c["type"] not in ("Circle3D", "Ellipse3D"):
                        unsupported += 1
        result = dict(
            terminated=True,
            execution=False,
            connectivity_max_gap_mm=max(gaps, default=0) * 1000,
            connectivity=all(g <= 1e-6 for g in gaps) if not unsupported else None,
            unsupported_connectivity=unsupported,
        )
        try:
            committed = execute_action_v03(
                status.complete_actions[0], feature, selections, state
            )
            import cadquery as cq

            wires = []
            faces = []
            for profile in feature["profiles"].values():
                outer, inner = profile_wires(profile, feature["transform"])
                wires.extend([outer, *inner])
                try:
                    faces.append(cq.Face.makeFromWires(outer, inner))
                except Exception:
                    faces.append(None)
            result.update(
                execution=bool(wires)
                and all(w.isValid() and w.IsClosed() for w in wires),
                wires=len(wires),
                scope="generated Sketch OCC wires only; no full-solid reconstruction",
            )
            boxes = [w.BoundingBox() for w in wires]
            result["bbox_mm"] = [
                min(getattr(b, k) for b in boxes) for k in ("xmin", "ymin", "zmin")
            ] + [max(getattr(b, k) for b in boxes) for k in ("xmax", "ymax", "zmax")]
            result["face_execution"] = bool(faces) and all(
                f is not None and f.isValid() and f.Area() > 1e-10 for f in faces
            )
            result["face_areas_mm2"] = [
                f.Area() if f is not None else None for f in faces
            ]
            result["sampled_points_mm"] = [
                p.toTuple()
                for w in wires
                for p in w.positions([i / 64 for i in range(64)])
            ]
        except Exception as e:
            result["error"] = type(e).__name__ + ": " + str(e)
        return result
    if status.complete_actions:
        return dict(complete=True)
    decision = grammar.next_decision()
    return dict(
        complete=False,
        category=decision.category,
        choices=list(getattr(decision, "choices", ())),
        role=getattr(decision, "numeric_role", None),
        kind=str(getattr(decision, "numeric_kind", "")),
    )


for line in sys.stdin:
    try:
        result = handle(json.loads(line))
    except Exception as e:
        result = dict(
            error=type(e).__name__ + ": " + str(e), execution=False, terminated=False
        )
    print(json.dumps(result), flush=True)
