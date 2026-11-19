import math
import unittest
from pcad_extended.grammar import (
    LABELS,
    REGISTRY,
    encode,
    parse,
    tokens_from_ids,
    pointer_selections,
    VOCABULARY,
    TOKEN_KIND,
)
from pcad_extended.numeric import quantize, dequantize
from pcad_extended.geometry import tagged as T, curve

B = {"kind": "BODY", "owner": "body_000001", "local_index": 0}
E = {"kind": "EDGE", "owner": "body_000001", "local_index": 0}
F = {"kind": "FACE", "owner": "body_000001", "local_index": 0}
P = {"kind": "PROFILE", "owner": "profile_000001", "local_index": 0}
PL = T("cplane", origin=[0, 0, 0], normal=[0, 0, 1], x_axis=[1, 0, 0])


class GrammarTests(unittest.TestCase):
    def test_aligned_pointer_lane(self):
        tree = T("sm", bodies=[B], plane=PL, combine="<no>")
        payload, _ = encode(tree)
        ids = payload["value_ids"]
        lane = payload["pointer_values"]
        self.assertEqual(len(ids), len(lane))
        self.assertNotIn("NA", VOCABULARY)
        self.assertEqual(pointer_selections(ids, lane), {1: B})
        for token, value in zip(tokens_from_ids(ids), lane):
            self.assertEqual(value, B if token in TOKEN_KIND else "NA")
        with self.assertRaises(ValueError):
            pointer_selections(ids, lane[:-1])
        bad = lane.copy()
        bad[1] = "NA"
        with self.assertRaises(ValueError):
            pointer_selections(ids, bad)
        bad = lane.copy()
        bad[3] = B
        with self.assertRaises(ValueError):
            pointer_selections(ids, bad)

    def test_signed_zero_and_domains(self):
        for role, R in [
            ("position_x", 1),
            ("extent_offset", 2),
            ("revolve_angle", 2 * math.pi),
        ]:
            self.assertEqual(quantize(0, role), 512)
            for value in [-R, 0, R]:
                self.assertEqual(dequantize(quantize(value, role), role), value)
        for value in [float("nan"), float("inf"), 1.1]:
            with self.assertRaises(ValueError):
                quantize(value, "sketch_uv_u")
        self.assertFalse(
            set(("<pe>", "<pd>", "<ref>", "<res>", "<pplane>", "<pdatum>", "NA"))
            & set(VOCABULARY)
        )
        for degree in range(1, 8):
            self.assertIn(f"<deg{degree}>", VOCABULARY)

    def test_twelve_productions_and_terminal(self):
        fixtures = [
            T(
                "ss",
                plane=PL,
                direction="<zp>",
                origin=[0, 0],
                rotation=0,
                scale=1,
                profiles=[
                    T(
                        "sp",
                        loops=[
                            T("sl", curves=[T("cir", center=[0.5, 0.5], radius=0.2)])
                        ],
                    )
                ],
                references=[],
            ),
            T(
                "se",
                profiles=[P],
                combine=T("new"),
                start=T("base"),
                extents=T("one", first=T("dist", distance=0.3)),
            ),
            T(
                "sr",
                profiles=[P],
                axis=T("zp"),
                combine=T("new"),
                extents=T("sym", angle=1.0),
            ),
            T(
                "sw",
                profiles=[P],
                path=[dict(entity=E, reverse=True)],
                orientation="<para>",
                transition="<right>",
                combine=T("new"),
            ),
            T("slo", profiles=[P, P], interpolation="<smooth>", combine=T("new")),
            T("sm", bodies=[B], plane=PL, combine="<no>"),
            T("sh", bodies=[B], faces=[], inside=0.1, outside=0, style="<sharp>"),
            T("sf", radius=0.1, edges=[E]),
            {
                "tag": "<sc>",
                "value": T(
                    "td",
                    distance_one=0.1,
                    distance_two=0.2,
                    pairs=[dict(edge=E, face=F), dict(edge=E, face=F)],
                ),
            },
            T("sb", operation="<cut>", targets=[B], tools=[B], tolerance=0.01),
            T("st", bodies=[B], transform=T("move", vector=[0, 0, 0.2])),
            T("spl", body=B, plane=PL, keep="<all>"),
        ]
        for tree in fixtures:
            payload, decoded = encode(tree)
            selected = {e["position"]: e["key"] for e in payload["pointer_targets"]}
            tokens = tokens_from_ids(payload["value_ids"])
            restored, events = parse(tokens, selected)
            self.assertEqual(decoded, restored)
            self.assertEqual(events, payload["pointer_targets"])
            self.assertEqual(
                set(selected), {i for i, t in enumerate(tokens) if t in TOKEN_KIND}
            )
            if tree["tag"] == "<sc>":
                self.assertEqual(
                    [e["slot"] for e in events], ["EDGE", "FACE", "EDGE", "FACE"]
                )
        payload, decoded = encode(terminal=True)
        self.assertEqual(tokens_from_ids(payload["value_ids"]), ["<em>"])

    def test_no_snap_and_no_pd_binding(self):
        with self.assertRaises(ValueError):
            parse(["<sf>", 10, "<pd>", "<end>", "<es>"], {})
        tree = T("sm", bodies=[B], plane=PL, combine="<no>")
        payload, _ = encode(tree)
        tokens = tokens_from_ids(payload["value_ids"])
        bindings = {e["position"]: e["key"] for e in payload["pointer_targets"]}
        bindings[tokens.index("<cplane>")] = B
        with self.assertRaises(ValueError):
            parse(tokens, bindings)

    def test_remaining_targets_and_ordered_sections(self):
        edges = [dict(E, local_index=i) for i in range(4)]
        for tree in (
            T("sf", radius=0.1, edges=edges),
            {"tag": "<sc>", "value": T("eq", distance=0.1, edges=edges)},
        ):
            payload, _ = encode(tree)
            self.assertEqual(
                [e["positive_keys"] for e in payload["pointer_targets"]],
                [edges[i:] for i in range(4)],
            )
        profiles = [dict(P, owner=f"profile_{i:06d}") for i in (1, 2)]
        payload, _ = encode(
            T("slo", profiles=profiles, interpolation="<smooth>", combine=T("new"))
        )
        self.assertEqual(
            [e["positive_keys"] for e in payload["pointer_targets"]],
            [[p] for p in profiles],
        )
        with self.assertRaises(ValueError):
            parse(["<sf>", 100, "<pface>", "<end>", "<es>"], {2: F})

    def test_two_body_transform_has_singleton_positives(self):
        bodies = [dict(B, owner=f"body_{i:06d}") for i in (1, 2)]
        payload, _ = encode(
            T("st", bodies=bodies, transform=T("move", vector=[0, 0, 0.2]))
        )
        self.assertEqual(
            [e["positive_keys"] for e in payload["pointer_targets"]],
            [[b] for b in bodies],
        )
        self.assertTrue(all(e["group"] is None for e in payload["pointer_targets"]))

    def test_nurbs_invalid_quantized_weights(self):
        tree = T(
            "nu",
            degree="<deg1>",
            poles=[[0, 0], [1, 1]],
            knots=dict(values=[0, 0, 1, 1]),
            weights=T("w", values=[0, 1]),
        )
        with self.assertRaises(ValueError):
            curve(tree, 2)


if __name__ == "__main__":
    unittest.main()
