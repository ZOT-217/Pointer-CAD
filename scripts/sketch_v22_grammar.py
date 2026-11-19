"""Causal v2.2 parser context; physical atoms retain v2.1 grammar vocabulary."""

from dataclasses import dataclass
from scripts.sketch_v2_grammar import (
    SketchCursorV2,
    CausalSketchGrammarV2,
    NumericDecision,
    legacy,
)
from scripts.sketch_v22_codec import MAX_DEGREE, operation_role


@dataclass(frozen=True)
class StructuredDecision(NumericDecision):
    structured_context: dict | None = None


class SketchCursorV22(SketchCursorV2):
    def integer(self, marker="<iv>", *, minimum=0, count=False):
        role = (getattr(self, "structured_field", None) or {}).get("role", "count")
        try:
            value = super().integer(marker, minimum=minimum, count=count)
        except legacy._DecisionRequired as e:
            if getattr(e.decision, "category", None) != "numeric":
                raise
            raise legacy._DecisionRequired(
                StructuredDecision(
                    e.decision.numeric_kind,
                    "integer",
                    structured_context={"role": role, "minimum": minimum},
                )
            )
        if role == "degree" and value > MAX_DEGREE:
            self.fail("degree exceeds OCC support", "semantic_validation")
        if value > 65535:
            self.fail("uint16 count exceeded", "semantic_validation")
        return value

    def number(self, marker=None):
        try:
            return super().number(marker)
        except legacy._DecisionRequired as e:
            d = e.decision
            if getattr(d, "category", None) != "numeric":
                raise
            old = getattr(d, "numeric_role", "scalar")
            role = {
                "length": "signed_length",
                "angle": "angle",
                "direction": "direction",
                "integer": "count",
            }.get(old, "dimensionless")
            context = {}
            if old == "knot":
                role = "knot_step" if self.nurbs_scalars else "knot_initial"
                if self.nurbs_scalars:
                    context["previous"] = self.nurbs_scalars[-1]
            elif old == "weight":
                role = "positive_weight"
            elif (
                old == "length"
                and self.curve in ("<circle>", "<ellipse>", "<earc>")
                and self.local_index >= 1
            ):
                role = "positive_length"
            context = getattr(self, "structured_field", None) or {
                "role": role,
                **context,
            }
            raise legacy._DecisionRequired(
                StructuredDecision(d.numeric_kind, old, structured_context=context)
            )


class ActionReaderV22(legacy._ActionReaderV03):
    def parameter(self, slot, kind, role):
        previous = getattr(self.c, "structured_field", None)
        semantic = operation_role(role)
        if semantic:
            self.c.structured_field = {"role": semantic, "parameter_role": role}
        try:
            return super().parameter(slot, kind, role)
        finally:
            self.c.structured_field = previous


class CausalSketchGrammarV22(CausalSketchGrammarV2):
    reader_class = ActionReaderV22
    cursor_class = SketchCursorV22
