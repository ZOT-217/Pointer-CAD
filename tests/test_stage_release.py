import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from pcad_extended import CONTRACT, VERSION
from pcad_extended.build.stage_release import stage_record


class StageReleaseTest(unittest.TestCase):
    def test_reject_missing_snapshot(self):
        entry = dict(
            source="source",
            record_key="key",
            identity=["key"],
            split="train",
            contract=CONTRACT,
        )
        label = dict(
            entry,
            format=VERSION,
            crs="pruned-crs.json",
            actions=[],
            end=dict(snapshot="native/state.json"),
        )
        row = dict(
            entry, actions=0, assets=dict(supervision={}, native=dict(members=[]))
        )
        with (
            TemporaryDirectory() as root,
            patch(
                "pcad_extended.build.stage_release.read_asset",
                return_value=json.dumps(label),
            ),
        ):
            with self.assertRaisesRegex(ValueError, "missing action snapshot"):
                stage_record(Path(root), Path(root) / "sample", row, False)
