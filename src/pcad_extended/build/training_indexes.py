"""Write the conditioning-specific indexes consumed by FinalRelease."""

import json

from cadquery2crs.cq_assets.storage import sha256_file
from cadquery2crs.pipeline.unit_runner import SPLITS, membership_key
from pcad_extended import CONTRACT


def write_training_indexes(output, retained, conditioning):
    """Write an explicit training cohort using the configured conditioning locators."""
    revisions = {
        r.get("normalization_version", "sketch-full-circle-v1") for r in retained
    }
    if len(revisions) > 1:
        raise ValueError("mixed_normalization_versions")
    indexes = output / "training-ready"
    indexes.mkdir()
    required = (
        ("rgb", "pointcloud_surface") if conditioning == "rgb-point" else ("rgb",)
    )
    counts = {}
    for split in SPLITS:
        rows = sorted((r for r in retained if r["split"] == split), key=membership_key)
        if any(r.get("contract") != CONTRACT for r in rows):
            raise ValueError("compiled_supervision_contract_mismatch")
        ready = [
            r for r in rows if all(r["conditioning_coverage"][k] for k in required)
        ]
        with (indexes / f"{split}_records.jsonl").open("x") as stream:
            for r in ready:
                stream.write(json.dumps(r) + "\n")
        counts[split] = dict(
            ready=len(ready),
            missing_conditioning=len(rows) - len(ready),
            construction_actions=sum(r["actions"] for r in ready),
            supervised_actions=sum(len(r["action_lengths"]) for r in ready),
        )
    return dict(
        contract=CONTRACT,
        conditioning=conditioning,
        counts=counts,
        index_sha256={s: sha256_file(indexes / f"{s}_records.jsonl") for s in SPLITS},
        normalization_version=next(iter(revisions), None),
    )
