"""Sketch-v2 reference parser; reuses all existing B+ Action/Pointer semantics.

This module is deliberately torch-free for the existing isolated CAD worker.
"""

from dataclasses import dataclass
from cadquery2crs.representation import parser_v03 as legacy
from cadquery2crs.representation.ir import ParameterKind, Point3D
from cadquery2crs.representation.geometry_parser_v02 import PointerParseError
from cadquery2crs.representation.bindings_v02 import BindingErrorV02


@dataclass(frozen=True)
class NumericDecision:
    numeric_kind: object
    numeric_role: str
    category: str = "numeric"
    choices: tuple = ()


class SketchCursorV2(legacy._PrefixCursorV03):
    def __init__(self, tokens):
        super().__init__(tokens)
        self.vertices = []
        self.curve = None
        self.local_index = 0
        self.counts = []
        self.nurbs_scalars = []
        self.nurbs_refs = False
        self.feedback_role = None
        self.previous_vertex = None
        self.loop_open = False
        self.shared_loop = True

    def take(self):
        previous = self.tokens[self.position - 1] if self.position else None
        token = super().take()
        if (
            token in ("<sl>", "<sp>", "<sref>", "<result_bodies>", "<es>")
            and self.loop_open
        ):
            if self.shared_loop and self.vertices and self.previous_vertex != 0:
                self.fail(
                    "shared endpoint loop must close with V0 before ending",
                    "semantic_validation",
                )
            self.loop_open = False
        if token == "<sl>":
            self.loop_open = True
            self.shared_loop = True
        if token in ("<ss>", "<sl>", "<sp>", "<sref>"):
            self.vertices = []
            self.previous_vertex = None
            self.curve = None
        if previous == "<sx>":
            if self.curve not in ("<line>", "<arc>", "<nurbs>", "<polyline>"):
                self.previous_vertex = None
            self.vertices_before_curve = self.vertices[:]
            self.previous_before_curve = self.previous_vertex
            self.curve = token
            if token in ("<circle>", "<ellipse>", "<earc>"):
                self.shared_loop = False
            self.local_index = 0
            self.counts = []
            self.nurbs_scalars = []
            self.nurbs_refs = False
        return token

    def integer(self, marker="<iv>", *, minimum=0, count=False):
        value = super().integer(marker, minimum=minimum, count=count)
        if self.feedback_role != "integer" and self.curve in ("<nurbs>", "<polyline>"):
            self.counts.append(value)
        return value

    def number(self, marker=None):
        kinds = {
            "<lv>": ParameterKind.LENGTH,
            "<av>": ParameterKind.ANGLE,
            "<sv>": ParameterKind.SCALAR,
        }
        kind = kinds.get(marker, self.numeric_context)
        role = {ParameterKind.LENGTH: "length", ParameterKind.ANGLE: "angle"}.get(
            kind, self.feedback_role or "scalar"
        )
        if self.curve == "<nurbs>" and marker == "<sv>" and len(self.counts) >= 3:
            role = "knot" if len(self.nurbs_scalars) < self.counts[2] else "weight"
        if marker is not None:
            self.expect(marker)
        if self.peek() is None:
            raise legacy._DecisionRequired(NumericDecision(kind, role))
        value = super().number()
        if role in ("knot", "weight"):
            self.nurbs_scalars.append(value)
        return value

    def vector(self, marker="<dir>"):
        prior = self.feedback_role
        self.feedback_role = "direction"
        try:
            return super().vector(marker)
        finally:
            self.feedback_role = prior

    def local_point(self, marker=None):
        if marker:
            self.expect(marker)
        boundary = self.curve in ("<line>", "<arc>") and self.local_index < 2
        if self.curve in ("<nurbs>", "<polyline>"):
            count = self.counts[1] if self.curve == "<nurbs>" else self.counts[0]
            boundary = self.local_index in (0, count - 1)
        may_reference = (
            self.previous_vertex is not None
            if self.local_index == 0
            else bool(self.vertices)
        )
        if boundary and may_reference:
            # Both alternatives already belong to the canonical 121-label head.
            token = self.choice(("<lv>", "<iv>"))
        else:
            token = self.expect("<lv>")
        if token == "<iv>":
            index = self.previous_vertex if self.local_index == 0 else 0
            if index is None or not 0 <= index < len(self.vertices):
                self.fail(
                    "vertex reference is outside this loop", "semantic_validation"
                )
            point = self.vertices[index]
            self.nurbs_refs |= self.curve == "<nurbs>"
        else:
            prior = self.numeric_context
            self.numeric_context = ParameterKind.LENGTH
            try:
                point = Point3D(self.number(), self.number("<lv>"), 0.0)
            finally:
                self.numeric_context = prior
            if boundary:
                self.vertices.append(point)
                index = len(self.vertices) - 1
        if boundary:
            self.previous_vertex = index
        self.local_index += 1
        return point

    def boolean(self):
        periodic = super().boolean()
        if self.curve == "<nurbs>":
            degree, count, knot_count = self.counts
            knots = self.nurbs_scalars[:knot_count]
            unsupported = (
                periodic
                or knot_count != count + degree + 1
                or not knots
                or knots[0] >= knots[-1]
                or knots[: degree + 1] != [knots[0]] * (degree + 1)
                or knots[-degree - 1 :] != [knots[-1]] * (degree + 1)
            )
            if unsupported:
                if self.nurbs_refs:
                    self.fail(
                        "NURBS vertex references require confirmed nonperiodic clamping",
                        "semantic_validation",
                    )
                self.vertices = self.vertices_before_curve
                self.previous_vertex = None
                self.shared_loop = False
        return periodic


class CausalSketchGrammarV2(legacy.CausalGrammarV03):
    def _status(self, tokens):
        cursor = getattr(self, "cursor_class", SketchCursorV2)(tokens)
        reader = getattr(self, "reader_class", legacy._ActionReaderV03)(
            cursor,
            self.bindings,
            self.action_offset,
            self.profile_count,
            self.reference_count,
            self.feature_counts,
            incremental=True,
        )
        actions = []
        try:
            self.bindings.check()
            while cursor.peek() != "<em>":
                if cursor.peek() is None and reader.result_bodies is not None:
                    raise legacy._DecisionRequired(
                        legacy.NextDecisionV03("grammar", ("<em>",))
                    )
                actions.append(reader.action())
            cursor.expect("<em>")
            if cursor.peek() is not None or reader.result_bodies is None:
                cursor.fail("invalid final result bodies or trailing atoms")
            if reader.used_positions != {p.position for p in self.bindings.pointers}:
                cursor.fail(
                    "binding supplied at an unused position", "reference_binding"
                )
            return legacy.PrefixStatusV03(
                tuple(actions), None, True, reader.result_bodies
            )
        except legacy._PointerRequired as exc:
            return legacy.PrefixStatusV03(
                tuple(actions), exc.decision, False, reader.result_bodies
            )
        except legacy._DecisionRequired as exc:
            return legacy.PrefixStatusV03(
                tuple(actions), None, False, reader.result_bodies, exc.decision
            )
        except BindingErrorV02 as exc:
            raise PointerParseError(
                "reference_binding", cursor.position, str(exc)
            ) from exc
