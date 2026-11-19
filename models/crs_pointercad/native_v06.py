"""Direct consumer for published B3 pointer/0.3 sample overlays.

The v0.6 index only locates B3 JSON and already certified Native/image assets.
It does not transform older sequence supervision at model runtime.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Mapping

from .images import Stage2ImageManifest, Zero2CADArrowImageProvider
from .native_v05 import (
    CertifiedPointerV05Corpus,
    CertifiedRecordV05,
    V06,
    V06_GRAMMAR_SHA256,
    require,
    validate_v06_targets,
)


INDEX_SCHEMA = "pointer-v06-b4-train2k-selection-v1"
OVERLAY_SCHEMA = "native-v2-pointer-v06-overlay-v1"
B3_PRODUCER = "b3-causal-bplus-v1"


def load_v06_selection(path: str | Path) -> dict[str, Any]:
    location = Path(path).resolve()
    document = json.loads(location.read_text(encoding="utf-8"))
    from .sketch_v2 import VERSION

    require(
        document.get("sketch_version") in (None, VERSION),
        "unsupported selection Sketch version",
    )
    require(
        document.get("schema") == INDEX_SCHEMA
        and document.get("representation") == "pointer/0.3"
        and document.get("supervision") == V06
        and document.get("grammar_vocabulary_sha256") == V06_GRAMMAR_SHA256,
        "selection is not canonical B3 v0.6",
    )
    train, validation = document.get("records"), document.get("validation_records")
    require(
        isinstance(train, list)
        and bool(train)
        and isinstance(validation, list)
        and bool(validation),
        "v0.6 selection needs train and fixed validation records",
    )
    train_ids = [tuple(row["identity"]) for row in train]
    validation_ids = [tuple(row["identity"]) for row in validation]
    require(
        len(set(train_ids)) == len(train_ids)
        and len(set(validation_ids)) == len(validation_ids)
        and not set(train_ids) & set(validation_ids),
        "v0.6 selection duplicates or overlaps physical records",
    )
    require(
        all(len(identity) == 4 for identity in train_ids + validation_ids)
        and document.get("distinct_train_records") == len(train)
        and document.get("fixed_validation_records") == len(validation),
        "v0.6 selection identity or record counts differ",
    )
    purpose = document.get("selection_purpose")
    expected_full_sizes = {"full_train2k": 2048, "full_train8k": 8192}
    valid_existing_full = (
        purpose in expected_full_sizes
        and len(train) == expected_full_sizes[purpose]
        and len(validation) == 128
    )
    valid_train500k = (
        purpose == "full_train500k_actions"
        and len(train) > 8192
        and len(validation) == 128
        and document.get("actions_per_epoch", 0) >= 500000
    )
    require(
        purpose == "smoke" or valid_existing_full or valid_train500k,
        "v0.6 selection has an unsupported purpose or full-selection size",
    )
    development = document.get("development_records", [])
    require(isinstance(development, list), "development records must be a list")
    development_ids = [tuple(row["identity"]) for row in development]
    test_records = document.get("test_records", [])
    require(isinstance(test_records, list), "test records must be a list")
    test_ids = [tuple(row["identity"]) for row in test_records]
    require(
        len(set(development_ids)) == len(development_ids)
        and not set(train_ids) & set(development_ids)
        and not set(validation_ids) & set(development_ids),
        "v0.6 selection duplicates or overlaps Internal Dev records",
    )
    require(
        len(set(test_ids)) == len(test_ids)
        and not set(train_ids) & set(test_ids)
        and not set(validation_ids) & set(test_ids)
        and not set(development_ids) & set(test_ids),
        "v0.6 selection duplicates or overlaps official Test records",
    )
    require(
        len(document.get("fit_record_identities", ())) > 0
        and set(map(tuple, document["fit_record_identities"])) <= set(train_ids),
        "v0.6 fit subset differs from training identities",
    )
    require(
        sum(row["actions"] for row in train) == document.get("actions_per_epoch")
        and sum(row["pointers"] for row in train)
        == document.get("pointer_targets_per_epoch"),
        "v0.6 selection action/pointer counts differ",
    )
    document["_index_path"] = location
    document["_overlay_root"] = Path(
        document.get("overlay_root", location.parent)
    ).resolve()
    return document


class _V06Images:
    def __init__(self, rows):
        self.rows = {tuple(row["identity"]): row for row in rows}
        self._manifests = {}
        self._arrow = None

    def images_for(self, identity):
        key = tuple(identity)
        row = self.rows[key]
        if row["image_source"] == "canonical_render":
            if key not in self._manifests:
                manifest = Stage2ImageManifest(row["image_manifest"])
                require(
                    key in manifest.entries,
                    "v0.6 image manifest lacks the selected identity",
                )
                self._manifests[key] = manifest
            return self._manifests[key].images_for(key)
        require(row["image_source"] == "fixed_arrow", "unknown v0.6 image source")
        if self._arrow is None:
            self._arrow = Zero2CADArrowImageProvider(
                row["image_index"], row["arrow_root"]
            )
        return self._arrow.images_for(key)


@dataclass(frozen=True)
class CertifiedRecordV06(CertifiedRecordV05):
    """Same certified Native state handle with a canonical v0.6 supervision."""


class CertifiedPointerV06Corpus(CertifiedPointerV05Corpus):
    """Read one versioned selection, reusing the proven Native state bridge."""

    def __init__(self, selection: Mapping[str, Any], *, split: str):
        require(
            split in {"train", "validation", "development", "test"},
            "unknown v0.6 corpus split",
        )
        root = Path(
            selection.get("_overlay_root", Path(selection["_index_path"]).parent)
        ).resolve()
        rows = selection[
            {
                "train": "records",
                "validation": "validation_records",
                "development": "development_records",
                "test": "test_records",
            }[split]
        ]
        self.root = root
        self.manifest = selection
        self.records = {}
        self.counts = Counter()
        self.images = _V06Images(rows)
        for row in rows:
            identity = tuple(row["identity"])
            overlay_path = (root / row["overlay"]).resolve()
            require(
                overlay_path.is_relative_to(root),
                "v0.6 overlay escapes its selection root",
            )
            overlay = json.loads(overlay_path.read_text(encoding="utf-8"))
            require(
                overlay.get("schema") == OVERLAY_SCHEMA
                and overlay.get("producer_version") == B3_PRODUCER,
                "sample does not contain a canonical B3 v0.6 overlay",
            )
            supervision = overlay["supervision"]
            require(
                selection.get("sketch_version")
                == overlay.get("sketch_version")
                == supervision.get("sketch_version"),
                "selection and overlay Sketch versions differ",
            )
            self.counts.update(validate_v06_targets(supervision))
            evidence = overlay["evidence"]
            require(
                tuple(evidence["anchor"]["identity"]) == identity
                and evidence["execution_id"]
                == row["execution_id"]
                == supervision["execution"]["execution_id"],
                "v0.6 overlay execution or physical identity differs",
            )
            source = next(
                item for item in evidence["source_artifacts"] if item["role"] == "crs"
            )
            require(
                source["sha256"]
                == row["crs_sha256"]
                == overlay["source_crs_sha256"]
                == supervision["execution"]["provenance"]["crs_sha256"],
                "v0.6 source CRS identity differs",
            )
            native_root = Path(row["native_record"]).resolve().parent
            native = json.loads(
                (native_root / "record.json").read_text(encoding="utf-8")
            )
            require(
                native["identity"] == list(identity)
                and native["admission"]["status"] == "PASS"
                and native["record_pack_sha256"]
                == row["record_pack_sha256"]
                == dict(evidence["anchor"]["files"])["record.pack"],
                "v0.6 Native pack identity differs",
            )
            require(
                len(overlay["pointer_associations"])
                == len(supervision["pointer_targets"]),
                "v0.6 pointer proof count differs",
            )
            for target, association in zip(
                supervision["pointer_targets"], overlay["pointer_associations"]
            ):
                proof = association["proof"]
                bank = supervision["candidate_banks"][target["candidate_bank"]]
                require(
                    (
                        association["position"],
                        association["action_index"],
                        association["representative"],
                    )
                    == (
                        target["position"],
                        target["action_index"],
                        target["canonical_target"],
                    )
                    and (proof["candidate"], proof["bank_index"], proof["kind"])
                    == (
                        target["target_candidate"],
                        target["target_index"],
                        target["kind"],
                    )
                    and bank["kind"] == target["kind"]
                    and bank["candidates"][target["target_index"]]["key"]
                    == target["target_candidate"],
                    "v0.6 target differs from its certified CandidateKey",
                )
            conditioning = native["conditioning"]
            require(
                conditioning["source"]
                in {
                    "dataset_annotation",
                    "legacy_pointercad_adapter_constant",
                    "expanded9k_fixed_constant",
                },
                "v0.6 conditioning source differs",
            )
            supervised = {
                **supervision,
                "conditioning": {key: conditioning[key] for key in ("text", "source")},
            }
            entry = {
                "record_pack_sha256": row["record_pack_sha256"],
                "execution_id": row["execution_id"],
            }
            self.records[identity] = CertifiedRecordV06(
                identity, supervised, overlay, native_root, entry
            )
        self._pack = None
        self._pack_identity = None
        self._use_published_overlay = True
