"""Endpoint rounding and CRS-supported tools-only Union regressions."""

import math
import unittest
from pcad_extended.numeric import RANGES, quantize, dequantize
from pcad_extended.geometry import tagged as T
from pcad_extended.grammar import encode, parse, tokens_from_ids, VOCABULARY

B1 = dict(kind="BODY", owner="body_000001", local_index=0)
B2 = dict(kind="BODY", owner="body_000002", local_index=0)


class EndpointUnionTests(unittest.TestCase):
    def test_four_endpoint_ulps_only(self):
        for slot, (lo, hi) in RANGES.items():
            for end, direction in ((lo, -1), (hi, 1)):
                with self.subTest(slot=slot, end=end):
                    for ulps in (1, 2, 3, 4):
                        value = end + direction * ulps * math.ulp(end)
                        self.assertEqual(quantize(value, slot), quantize(end, slot))
                        self.assertEqual(dequantize(quantize(value, slot), slot), end)
                    with self.assertRaisesRegex(ValueError, "out_of_range"):
                        quantize(end + direction * 5 * math.ulp(end), slot)
        for value, slot in [
            (1.0000000001, "position_x"),
            (-1.31, "sketch_cs_origin_a"),
            (2.13, "sketch_local_scale"),
            (-1e-16, "curve_radius"),
        ]:
            with self.assertRaisesRegex(ValueError, "out_of_range"):
                quantize(value, slot)
        for value in (float("nan"), float("inf"), -float("inf")):
            with self.assertRaisesRegex(ValueError, "nonfinite"):
                quantize(value, "position_x")

    def test_union_empty_targets_singleton_tools(self):
        tree = T("sb", operation="<join>", targets=[], tools=[B1, B2])
        payload, decoded = encode(tree)
        self.assertEqual(decoded["value"]["targets"], [])
        events = payload["pointer_targets"]
        self.assertEqual([x["positive_keys"] for x in events], [[B1], [B2]])
        self.assertEqual(
            [x["field"] for x in events], [["<sb>", "tools", 0], ["<sb>", "tools", 1]]
        )
        parsed, again = parse(
            tokens_from_ids(payload["value_ids"]),
            {x["position"]: x["key"] for x in events},
        )
        self.assertEqual(parsed, decoded)
        self.assertEqual(again, events)
        self.assertEqual(len(payload["pointer_values"]), len(payload["value_ids"]))
        self.assertEqual(len(VOCABULARY), 1120)
        # Union with targets and no tools remains valid.
        encode(T("sb", operation="<join>", targets=[B1, B2], tools=[]))

    def test_empty_union_and_other_target_lists_rejected(self):
        for op in ("<join>", "<cut>", "<int>"):
            with self.assertRaisesRegex(ValueError, "empty_required_list"):
                encode(
                    T(
                        "sb",
                        operation=op,
                        targets=[],
                        tools=[] if op == "<join>" else [B1],
                    )
                )
        with self.assertRaisesRegex(ValueError, "empty_required_list"):
            parse(["<sb>", "<join>", "<end>", "<end>", "<es>"], {})

    def test_frozen_membership_overrides_source_split_alias(self):
        from scripts.pcad_retry_supervision import member_row

        original = dict(
            record_key="same", split="validation", source="Zero2CAD", identity={}
        )
        member = dict(record_key="same", split="val", source="Zero2CAD")
        merged = member_row(original, member)
        self.assertEqual(merged["split"], "val")
        self.assertEqual(original["split"], "validation")
        with self.assertRaises(AssertionError):
            member_row(original, dict(member, record_key="different"))
