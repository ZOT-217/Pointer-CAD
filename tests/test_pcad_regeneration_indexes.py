"""Stage indexes must retain primary CRS products after training rejection."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from cadquery2crs.production.pcad.merge import merge
from pcad_extended.build.snapshots import dump
from scripts.pcad_publish import publish
from scripts.pcad_regeneration_report import report


class RegenerationIndexTests(unittest.TestCase):
    def test_merge_and_publish_all_stage_products(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            man = root / "man"
            man.mkdir()
            shards = root / "shards"
            folder = shards / "000"
            folder.mkdir(parents=True)
            dump(
                man / "manifest.json",
                dict(
                    counts={"train": {"records": 3, "actions": 6}},
                    shards=[dict(shard=0, manifest="shard-000.jsonl")],
                ),
            )
            rows = []
            for i in range(3):
                dest = folder / "records" / str(i)
                dest.mkdir(parents=True)
                dump(dest / "pruned-crs.json", {"record": i})
                (dest / "native").mkdir()
                if i == 0:
                    dump(dest / "supervision.json", {"record": i})
                rows.append(
                    dict(
                        record_key=str(i),
                        source="fixture",
                        split="train",
                        operation_histogram={"Sketch": 1},
                        status="retained" if i == 0 else "filtered",
                        reason="fixture:supervision" if i == 1 else "fixture:native",
                        stages=dict(
                            pruned_json=True,
                            native=i < 2,
                            supervision=i == 0,
                            stage="complete"
                            if i == 0
                            else "supervision"
                            if i == 1
                            else "native",
                            result_bodies=2,
                        ),
                        path=f"records/{i}/supervision.json" if i == 0 else None,
                        crs_path=f"records/{i}/pruned-crs.json",
                        native_path=f"records/{i}/native" if i < 2 else None,
                        actions=1,
                        source_operation_histogram={"Sketch": 1},
                        action_lengths=[3, 1],
                        tokens=4,
                        max_candidate_bank=2,
                        native_blocks_transformed=0,
                        native_terminal_sampled=2,
                        native_seconds=1,
                        pruned_actions=0,
                    )
                )
            (folder / "records.jsonl").write_text(
                "".join(json.dumps(r) + "\n" for r in rows)
            )
            (man / "shard-000.jsonl").write_text(
                "".join(
                    json.dumps({k: r[k] for k in ("source", "record_key", "split")})
                    + "\n"
                    for r in rows
                )
            )
            dump(folder / "complete.json", dict(seconds=2))
            dump(folder / "run.json", dict(records=3, workers=1))
            summary = merge(man, shards, root / "indexes")
            self.assertEqual(
                summary["stages"], dict(pruned_json=3, native=2, supervision=1)
            )
            self.assertEqual(
                summary["multi_result"], dict(pruned_json=3, native=2, supervision=1)
            )
            for suffix, count in [("pruned_json", 3), ("native", 2), ("records", 1)]:
                self.assertEqual(
                    len(
                        (root / "indexes" / f"train_{suffix}.jsonl")
                        .read_text()
                        .splitlines()
                    ),
                    count,
                )
            self.assertTrue(report(folder)["complete"])
            with patch("scripts.pcad_publish.DESTINATION", root / "published"):
                publish(root / "indexes", root / "published")
            for i in range(3):
                self.assertTrue(
                    (
                        root
                        / "published/records/train"
                        / f"{i:06d}"
                        / "pruned-crs.json"
                    ).exists()
                )
            row = json.loads(
                (root / "published/indexes/train_records.jsonl").read_text()
            )
            self.assertEqual(row["path"], "records/train/000000/supervision.json")
            self.assertEqual(row["crs_path"], "records/train/000000/pruned-crs.json")


if __name__ == "__main__":
    unittest.main()
