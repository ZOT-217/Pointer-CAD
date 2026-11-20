"""Dependency-pruning correctness on small executable CRS fixtures."""

import unittest
from copy import deepcopy
from cadquery2crs.crs.pruning import prune
from pcad_extended.pruning import prefix_native
from pcad_extended.admission import require_active_results
from pcad_extended.geometry import tagged as T
from pcad_extended.runtime import State, key_dict
from tests.test_pcad_extended_execution import run, PLANE


def sketch(state):
    return run(
        T(
            "ss",
            plane=PLANE,
            direction="<zp>",
            origin=[0, 0],
            rotation=0,
            scale=1,
            profiles=[
                T(
                    "sp",
                    loops=[T("sl", curves=[T("cir", center=[0.5, 0.5], radius=0.2)])],
                )
            ],
            references=[],
        ),
        state,
    )[0]


def extrude(state):
    return run(
        T(
            "se",
            profiles=[key_dict(state.bank("PROFILE")[-1])],
            combine=T("new"),
            start=T("base"),
            extents=T("one", first=T("dist", distance=0.4)),
        ),
        state,
    )[0]


def document(state, roots):
    return dict(
        schema_version="0.7-draft",
        features=state.features,
        sequence=list(state.sequence),
        selections=state.context.selections,
        result_bodies=[{"body": b} for b in roots],
    )


class PruningTests(unittest.TestCase):
    def test_prune_unused_sketch_profiles_and_references_then_execute(self):
        profile = T(
            "sp", loops=[T("sl", curves=[T("cir", center=[0.5, 0.5], radius=0.2)])]
        )
        reference = T(
            "cref",
            geometry=T("ln", start=[0.5, 0.5, 0], end=[0.5, 0.5, 0.8]),
            roles=["<fi>"],
            projection=None,
        )
        state, _, _ = run(
            T(
                "ss",
                plane=PLANE,
                direction="<zp>",
                origin=[0, 0],
                rotation=0,
                scale=1,
                profiles=[profile, profile],
                references=[reference, reference],
            ),
            State(),
        )
        state, _, _ = run(
            T(
                "sw",
                profiles=[key_dict(state.bank("PROFILE")[1])],
                path=[
                    dict(
                        entity=key_dict(state.bank("SKETCH_REFERENCE")[1]),
                        reverse=False,
                    )
                ],
                orientation="<perp>",
                transition="<right>",
                combine=T("new"),
            ),
            state,
        )
        source = document(state, ["body_000001"])
        unchanged = deepcopy(source)
        derived, meta = prune(source)
        self.assertEqual(source, unchanged)
        self.assertEqual(meta["removed_profiles"], ["profile_000001"])
        self.assertEqual(meta["removed_references"], ["reference_000001"])
        self.assertEqual(meta["id_map"]["profile_000002"], "profile_000001")
        self.assertEqual(meta["id_map"]["reference_000002"], "reference_000001")
        f = derived["features"]["sketch_000001"]
        self.assertEqual(list(f["profiles"]), ["profile_000001"])
        self.assertEqual(list(f["references"]), ["reference_000001"])
        from pcad_extended.encoder import Encoder

        encoder = Encoder(
            derived, {"sketches": {"sketch_000001": {"scale_global": 1}}}, {}
        )
        replay = State()
        for entry in derived["sequence"]:
            replay, _, _ = run(encoder.action(entry["feature"]), replay)
        self.assertEqual(list(replay.active_bodies), meta["derived_result_bodies"])
        self.assertTrue(replay.context.bodies["body_000001"].isValid())

    def test_remove_complete_branch_rekey_and_prefix(self):
        state = extrude(sketch(extrude(sketch(State()))))
        source = document(state, ["body_000002"])
        unchanged = deepcopy(source)
        derived, meta = prune(source)
        self.assertEqual(source, unchanged)
        self.assertEqual(meta["source_steps"], [2, 3])
        self.assertEqual(meta["removed_actions"], 2)
        self.assertEqual(derived["result_bodies"], [{"body": "body_000001"}])
        self.assertEqual(
            derived["features"]["extrude_000001"]["profiles"], ["profile_000001"]
        )
        raw = {
            "candidates": {
                "BODY": [
                    dict(key=dict(kind="BODY", owner=b, local_index=0), geometry={})
                    for b in ("body_000001", "body_000002")
                ]
            }
        }
        snap, owners = prefix_native(raw, derived, meta, 1)
        self.assertEqual(owners, set())
        self.assertEqual(snap["candidates"]["BODY"], [])
        # Retained source operations independently execute to the derived live set.
        from cadquery2crs.crs.contexts import ReconstructionContext
        from cadquery2crs.crs.reconstruction import execute_feature

        c = ReconstructionContext(selections=derived["selections"])
        for entry in derived["sequence"]:
            f = derived["features"][entry["feature"]]
            effects = execute_feature(f, c)
            if f["type"] == "Sketch":
                c.profiles.update(
                    {p: (g, f["transform"]) for p, g in f["profiles"].items()}
                )
            else:
                self.assertEqual(len(effects.produced_shapes), 1)
                self.assertTrue(effects.produced_shapes[0].isValid())

    def test_noop_and_unsafe_mirror(self):
        state = extrude(sketch(State()))
        derived, meta = prune(document(state, ["body_000001"]))
        self.assertEqual(meta["removed_actions"], 0)
        state, _, _ = run(
            T(
                "sm",
                bodies=[key_dict(state.bank("BODY")[0])],
                plane=PLANE,
                combine="<no>",
            ),
            state,
        )
        with self.assertRaisesRegex(ValueError, "final_live_body_mismatch"):
            derived, _ = prune(document(state, ["body_000002"]))
            require_active_results(derived)
        derived, meta = prune(document(state, ["body_000001", "body_000002"]))
        self.assertEqual(meta["final_live_bodies"], ["body_000001", "body_000002"])

    def test_partial_split_outputs_preserved_upstream_rejected_by_pcad(self):
        state = extrude(sketch(State()))
        plane = T("cplane", origin=[0, 0, 0.2], normal=[0, 0, 1], x_axis=[1, 0, 0])
        state, _, _ = run(
            T("spl", body=key_dict(state.bank("BODY")[0]), plane=plane, keep="<all>"),
            state,
        )
        self.assertEqual(len(state.active_bodies), 2)
        derived, metadata = prune(document(state, [state.active_bodies[0]]))
        self.assertEqual(len(derived["features"]["split_000001"]["body_outputs"]), 2)
        self.assertEqual(len(metadata["final_live_bodies"]), 2)
        with self.assertRaisesRegex(ValueError, "final_live_body_mismatch"):
            require_active_results(derived)


if __name__ == "__main__":
    unittest.main()
