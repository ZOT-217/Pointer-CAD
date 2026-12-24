"""Exact CPU reconstruction, owner identities and independent EOS input."""

import json
import tempfile
import unittest
from pathlib import Path
from collections import Counter
from unittest.mock import patch
import numpy as np
from cadquery2crs.crs.validation import document_v07_from_dict
from pcad_extended.build.compile import compile_record
from cadquery2crs.crs.pruning import prune
from cadquery2crs.dataset.records import prepare_record
from pcad_extended.build.admission import require_active_results
from pcad_extended.execution.state import State, key_dict
from pcad_extended.execution.executor import execute
from pcad_extended.representation.grammar import encode, tokens_from_ids
from pcad_extended.representation.geometry_codec import tagged as T
from tests.test_pcad_extended_pruning import document
from tests.test_pcad_extended_execution import run, PLANE


def extrude(state):
    return run(
        T(
            "se",
            profiles=[key_dict(state.bank("PROFILE")[-1])],
            combine=T("new"),
            start=T("base"),
            extents=T("one", first=T("dist", distance=0.8)),
        ),
        state,
    )[0]


def sketch(state):
    return run(
        T(
            "ss",
            plane=T(
                "cplane", origin=[-0.5, -0.5, 0], normal=[0, 0, 1], x_axis=[1, 0, 0]
            ),
            placement={},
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


class RegenerationTests(unittest.TestCase):
    def compile(self, source, root):
        path = root / "source.json"
        path.write_text(json.dumps(source))
        # Deliberately no terminal STEP, old Native or old pointer bindings.
        row = dict(
            record_key="fixture",
            source="fixture",
            split="train",
            identity={},
            operation_histogram=dict(Counter(e["type"] for e in source["sequence"])),
            assets={"crs": {"path": str(path)}, "rgb": {}},
        )
        prepared = prepare_record(row, root / "upstream")
        upstream_bytes = (root / "upstream/crs.json").read_bytes()
        report = compile_record(prepared, root / "outputs/data/builds")
        self.assertEqual((root / "upstream/crs.json").read_bytes(), upstream_bytes)
        return report

    def test_raw_row_is_rejected_without_creating_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "build"
            with self.assertRaisesRegex(ValueError, "prepared_crs_sample_required"):
                compile_record({"assets": {}}, output)
            self.assertFalse(output.exists())

    def test_numeric_overflow_is_rejected_before_native(self):
        state = extrude(sketch(State()))
        state, _, _ = run(
            T(
                "sm",
                bodies=[key_dict(state.bank("BODY")[0])],
                plane=PLANE,
                combine="<no>",
            ),
            state,
        )
        source = document(state, list(state.active_bodies))
        # Moving the mirror origin along its X axis leaves the plane unchanged,
        # but pushes that explicitly encoded coordinate outside the grid.
        source["features"]["mirror_000001"]["mirror_plane"]["origin"]["x"] += 1
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("pcad_extended.build.compile.replay_source_prefixes") as replay,
        ):
            root = Path(tmp)
            with self.assertRaisesRegex(ValueError, "out_of_range:plane_origin_x:"):
                self.compile(source, root)
            replay.assert_not_called()
            build = root / "outputs/data/builds"
            stages = json.loads((build / "stages.json").read_text())
            self.assertEqual(stages["stage"], "numeric_precheck")
            self.assertFalse(stages["native"])
            self.assertFalse((build / "native").exists())

    def test_recorded_cq_fillet_produces_edge_pointer_targets(self):
        import cadquery2crs as cq

        source = (
            cq.Workplane("XY")
            .rect(4, 6)
            .extrude(8)
            .edges("|Z")
            .fillet(0.2)
            .to_crs()
            .to_dict()
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            report = self.compile(source, root)
            data, _ = self.assert_snapshots(root / "outputs/data/builds")
            self.assertEqual(report["operation_histogram"]["FilletFeature"], 1)
            targets = data["actions"][-1]["pointer_targets"]
            self.assertTrue(any(target["key"]["kind"] == "EDGE" for target in targets))

    def assert_snapshots(self, root):
        data = json.loads((root / "supervision.json").read_text())
        for payload in [*data["actions"], data["end"]]:
            snap = json.loads((root / payload["snapshot"]).read_text())
            keys = set()
            for owner in snap["owners"]:
                info = json.loads(
                    (root / "native" / f"{owner['block']}.json").read_text()
                )
                self.assertEqual(info["owner"], owner["owner"])
                with np.load(root / "native" / f"{owner['block']}.npz") as arrays:
                    for name, rows in zip(
                        ("face_features", "edge_features", "loose_edge_features"),
                        info["keys"],
                    ):
                        self.assertEqual(len(arrays[name]), len(rows))
                        self.assertTrue(np.isfinite(arrays[name]).all())
                        self.assertTrue(all(k["owner"] == owner["owner"] for k in rows))
                        keys.update(tuple(k.values()) for k in rows)
                keys.add(("BODY", owner["owner"], 0))
            keys.update(("PROFILE", p, 0) for p in snap["profiles"])
            keys.update(("SKETCH_REFERENCE", p, 0) for p in snap["references"])
            keys.update(tuple(c["key"].values()) for c in snap["parameter_candidates"])
            for bank in snap["candidate_banks"].values():
                for k in bank:
                    self.assertIn(tuple(k.values()), keys)
        self.assertEqual(tokens_from_ids(data["end"]["value_ids"]), ["<em>"])
        self.assertFalse(data["end"]["pointer_targets"])
        return data, snap

    def test_single_and_multiple_results_without_external_assets(self):
        for multiple in (False, True):
            with self.subTest(multiple=multiple), tempfile.TemporaryDirectory() as tmp:
                state = extrude(sketch(State()))
                if multiple:
                    state = extrude(sketch(state))
                source = document(state, list(state.active_bodies))
                root = Path(tmp)
                report = self.compile(source, root)
                self.assertEqual(report["result_bodies"], 2 if multiple else 1)
                data, snap = self.assert_snapshots(root / "outputs/data/builds")
                self.assertEqual(set(snap["active_bodies"]), set(state.active_bodies))
                self.assertEqual(len(snap["owners"]), len(state.context.bodies))
                self.assertEqual(len(snap["profiles"]), 2 if multiple else 1)
                self.assertEqual(snap["parameter_candidates"], [])
                if multiple:
                    before = json.loads(
                        (
                            root
                            / "outputs/data/builds"
                            / data["actions"][-1]["snapshot"]
                        ).read_text()
                    )
                    self.assertEqual(before["owners"][0], snap["owners"][0])
                    self.assertEqual(len(before["owners"]), 1)
                end, _ = encode("<em>", terminal=True)
                _, results = execute(end["value_ids"], {}, state, terminal=True)
                self.assertEqual(results, [r["body"] for r in source["result_bodies"]])

    def test_pruned_selection_ids_and_branches_are_executable(self):
        state = extrude(sketch(State()))
        state, _, _ = run(
            T(
                "ss",
                plane=T(
                    "cplane",
                    origin=[-0.5, -0.5, 0.2],
                    normal=[0, 0, 1],
                    x_axis=[1, 0, 0],
                ),
                placement={},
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
            state,
        )
        state = extrude(state)
        source = document(state, ["body_000002"])
        derived, meta = prune(source)
        document_v07_from_dict(derived)
        self.assertEqual(list(derived["selections"]), ["selection_000001"])
        self.assertEqual(meta["id_map"]["selection_000002"], "selection_000001")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            report = self.compile(source, root)
            self.assertEqual(report["pruned_actions"], 2)
            data, snap = self.assert_snapshots(root / "outputs/data/builds")
            first = json.loads(
                (
                    root / "outputs/data/builds" / data["actions"][0]["snapshot"]
                ).read_text()
            )
            self.assertEqual(first["owners"], [])
            self.assertEqual(list(snap["profiles"]), ["profile_000001"])
            self.assertEqual(len(snap["owners"]), 1)

    def test_required_historical_owner_and_pointer_remain(self):
        state = extrude(sketch(State()))
        for amount in (0.1, 0.2):
            state, _, _ = run(
                T(
                    "st",
                    bodies=[key_dict(state.bank("BODY")[0])],
                    transform=T("move", vector=[amount, 0, 0]),
                ),
                state,
            )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.compile(document(state, list(state.active_bodies)), root)
            data, snap = self.assert_snapshots(root / "outputs/data/builds")
            self.assertEqual(len(snap["owners"]), 3)
            before = json.loads(
                (
                    root / "outputs/data/builds" / data["actions"][-1]["snapshot"]
                ).read_text()
            )
            self.assertEqual(len(before["candidate_banks"]["BODY"]), 2)
            self.assertEqual(
                len(data["actions"][-1]["pointer_targets"][0]["positive_keys"]), 1
            )

    def test_committed_reference_and_unused_sketch_declarations(self):
        profile = T(
            "sp", loops=[T("sl", curves=[T("cir", center=[0.5, 0.5], radius=0.2)])]
        )
        reference = T(
            "cref",
            geometry=T("ln", start=[0, 0, 0], end=[0, 0, 0.8]),
            roles=["<fi>"],
            projection=None,
        )
        state, _, _ = run(
            T(
                "ss",
                plane=T(
                    "cplane", origin=[-0.5, -0.5, 0], normal=[0, 0, 1], x_axis=[1, 0, 0]
                ),
                placement={},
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
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.compile(document(state, list(state.active_bodies)), root)
            data, snap = self.assert_snapshots(root / "outputs/data/builds")
            self.assertEqual(list(snap["references"]), ["reference_000001"])
            self.assertEqual(list(snap["profiles"]), ["profile_000001"])
            first = json.loads(
                (
                    root / "outputs/data/builds" / data["actions"][0]["snapshot"]
                ).read_text()
            )
            self.assertFalse(first["references"])
            self.assertEqual(
                data["actions"][1]["pointer_targets"][1]["key"]["owner"],
                "reference_000001",
            )

    def test_mirror_source_products_survive_but_not_hidden_eos_selection(self):
        state = extrude(sketch(State()))
        state, _, _ = run(
            T(
                "sm",
                bodies=[key_dict(state.bank("BODY")[0])],
                plane=PLANE,
                combine="<no>",
            ),
            state,
        )
        source = document(state, ["body_000002"])
        with self.assertRaisesRegex(ValueError, "final_live_body_mismatch"):
            derived, _ = prune(source)
            require_active_results(derived)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaisesRegex(ValueError, "final_live_body_mismatch"):
                self.compile(source, root)
            derived = json.loads(
                (root / "outputs/data/builds/pruned-crs.json").read_text()
            )
            document_v07_from_dict(derived)
            stage = json.loads((root / "outputs/data/builds/stages.json").read_text())
            self.assertTrue(stage["pruned_json"])
            self.assertFalse(stage["native"])
            self.assertFalse(stage["supervision"])
            self.assertFalse((root / "outputs/data/builds/supervision.json").exists())
            self.assertFalse((root / "outputs/data/builds/native").exists())
            upstream = json.loads((root / "upstream/record.json").read_text())
            self.assertEqual(upstream["status"], "prepared")
            self.assertTrue(upstream["validation"]["success"])

    def test_failed_exact_reconstruction_is_explicit(self):
        state = extrude(sketch(State()))
        source = document(state, ["body_000001"])
        source["features"]["extrude_000001"]["bounding_box"]["max_point"]["z"] += 1
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaisesRegex(
                ValueError, "reconstruction:checkpoint_mismatch"
            ):
                self.compile(source, root)
            report = json.loads((root / "upstream/reconstruction.json").read_text())
            self.assertFalse(report["success"])
            self.assertFalse((root / "upstream/record.json").exists())
            self.assertFalse((root / "outputs/data/builds").exists())
