"""Read PCAD training indexes from a compiled build or the historical overlay."""

import hashlib
import json
import math
from pathlib import Path
from cad_mllm_workspace_paths import local_path
from pcad_extended import VERSION, CONTRACT
from pcad_extended.conditioning.assets import ordered_rgb
from pcad_extended.conditioning.inputs import matched_record, multimodal_inputs


def read_index(path):
    digest = hashlib.sha256()
    rows = []
    with Path(path).open("rb") as stream:
        for line in stream:
            digest.update(line)
            if line.strip():
                rows.append(json.loads(line))
    return rows, digest.hexdigest()


class FinalRelease:
    def __init__(self, root, training_indexes, *, use_point=False):
        self.root = Path(local_path(root))
        indexes = Path(local_path(training_indexes))
        self.legacy_overlay = (
            indexes.resolve() != (self.root / "training-ready").resolve()
        )
        if self.legacy_overlay:
            receipt = json.loads((self.root / "TRANSFER_REPORT.json").read_text())
            if receipt.get("status") != "copy_and_representative_checks_complete":
                raise ValueError("completed_strict_overlay_transfer_required")
            membership = json.loads(
                (indexes.parent.parent / "membership.json").read_text()
            )
            required_assets = ("rgb", "pointcloud_surface")
        else:
            receipt = json.loads((self.root / "complete.json").read_text())
            membership = receipt.get("training")
            if receipt.get("format") != VERSION or not membership:
                raise ValueError("completed_pcad_training_build_required")
            conditioning = membership.get("conditioning")
            if conditioning not in ("rgb", "rgb-point") or (
                use_point and conditioning != "rgb-point"
            ):
                raise ValueError("training_build_conditioning_mismatch")
            required_assets = (
                ("rgb", "pointcloud_surface")
                if conditioning == "rgb-point"
                else ("rgb",)
            )
        if membership["contract"] != CONTRACT:
            raise ValueError("strict_membership_required")
        self.rows = {}
        self.fingerprint = {}
        self.counts = {}
        seen = set()
        for split in ("train", "val", "test"):
            rows, digest = read_index(indexes / f"{split}_records.jsonl")
            for row in rows:
                row["path"] = local_path(row["path"])
                key = (row["source"], row["record_key"])
                if (
                    key in seen
                    or row["split"] != split
                    or row["status"] != "retained"
                    or row.get("contract") != CONTRACT
                ):
                    raise ValueError("strict_split_membership_mismatch:" + str(key))
                seen.add(key)
                if (
                    len(row["action_lengths"]) != row["actions"] + 1
                    or row["action_lengths"][-1] != 1
                ):
                    raise ValueError("construction_plus_End_contract")
                if self.legacy_overlay:
                    if not Path(row["path"]).is_relative_to(
                        self.root / "records" / split
                    ):
                        raise ValueError("legacy_supervision_path:" + row["path"])
                elif not Path(row["path"]).is_absolute():
                    raise ValueError("absolute_supervision_path_required")
                if not all(
                    row["conditioning_coverage"].get(k) for k in required_assets
                ):
                    raise ValueError("missing_multimodal_locator")
            expected = membership["counts"][split]
            counts = {
                "records": len(rows),
                "construction_actions": sum(r["actions"] for r in rows),
                "supervised_actions": sum(len(r["action_lengths"]) for r in rows),
            }
            if counts != {
                "records": expected["ready"],
                "construction_actions": expected["construction_actions"],
                "supervised_actions": expected["supervised_actions"],
            }:
                raise ValueError("finalized_membership_changed:" + split)
            self.rows[split] = rows
            self.counts[split] = counts
            self.fingerprint[split] = digest
        if self.legacy_overlay and len(seen) != receipt["successful_records"]:
            raise ValueError("successful_member_count_mismatch")
        self.updates_per_epoch = math.ceil(
            self.counts["train"]["supervised_actions"] / 16
        )

    def path(self, row):
        return Path(row["path"])


class Actions:
    def __init__(
        self,
        release,
        split,
        processor,
        device,
        max_length=20992,
        *,
        conditioning_encoder=None,
        use_point=True,
    ):
        if split not in ("train", "val"):
            raise ValueError("test_not_a_training_or_validation_split")
        self.release = release
        self.split = split
        self.processor = processor
        self.device = device
        self.max_length = max_length
        self.rows = release.rows[split]
        self.actions = [
            (ri, ai)
            for ri, row in enumerate(self.rows)
            for ai in range(row["actions"] + 1)
        ]
        self.cached = None
        self.conditioning_encoder = conditioning_encoder
        self.use_point = use_point

    def item(self, ri, ai):
        if self.cached is None or self.cached[0] != ri:
            row = self.rows[ri]
            path = self.release.path(row)
            record = json.loads(path.read_text())
            if (
                record.get("contract") != CONTRACT
                or record["format"] != VERSION
                or len(record["actions"]) != row["actions"]
            ):
                raise ValueError("strict_supervision_contract_mismatch")
            if any(
                record[k] != row[k]
                for k in ("source", "record_key", "identity", "split")
            ):
                raise ValueError("supervision_index_identity_mismatch")
            if self.release.legacy_overlay and row["variant_id"] != "-".join(
                record["identity"][-2:]
            ):
                raise ValueError("variant_identity_mismatch")
            # Use the locators attached to this supervision record.
            inputs = multimodal_inputs(
                self.processor, record, self.device, use_point=self.use_point
            )
            # Same one-record lifetime as the old B+ visual cache. Only frozen
            # encoder outputs are retained; no trainable activations survive.
            if self.conditioning_encoder is not None:
                self.conditioning_encoder(inputs)
            self.cached = (ri, path.parent, record, inputs)
        _, root, record, inputs = self.cached
        payload = (
            record["actions"][ai] if ai < len(record["actions"]) else record["end"]
        )
        length = inputs["input_ids"].shape[1] + len(payload["value_ids"])
        if len(payload["value_ids"]) != self.rows[ri]["action_lengths"][ai]:
            raise ValueError("action_length_metadata_mismatch")
        if length > self.max_length:
            raise ValueError(
                f"sequence_guard record={record['record_key']} action={ai} positions={length} limit={self.max_length}"
            )
        snapshot = json.loads((root / payload["snapshot"]).read_text())
        return (inputs, payload, snapshot, root / "native"), length
