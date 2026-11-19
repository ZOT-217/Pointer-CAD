"""Focused CPU checks for Train2K selection identity and budget arithmetic."""

import copy

import pytest

from scripts.pointer_v05_train2k_data import (
    SELECTION_SCHEMA,
    Train2KCorpus,
    optimizer_budget,
    parse_sample_key,
    validate_selection,
)


def test_arrow_train_sample_key_keeps_physical_source_identity():
    key = (
        "ADSKAILab-Zero-To-CAD-100k__acacc66f794b478f__arrow-row__train__13407__"
        "fb9cf917-73bc-d41a-6fb3-f845c722b261"
    )
    assert parse_sample_key(key) == {
        "dataset": "ADSKAILab/Zero-To-CAD-100k",
        "revision": "acacc66f794b478f",
        "kind": "arrow-row",
        "split": "train",
        "row_index": 13407,
        "uuid": "fb9cf917-73bc-d41a-6fb3-f845c722b261",
    }
    with pytest.raises(ValueError, match="unsupported"):
        parse_sample_key(key.replace("__train__", "__test__"))


def test_train2k_selection_requires_distinct_train_records_and_no_e1_overlap():
    records = [
        {
            "sample_key": "key-1",
            "group_id": "group-a",
            "chunk_id": "chunk-1",
            "identity": ["zero2cad100k-train", "sample-1", "000", "v000"],
            "physical_source": {
                "dataset": "ADSKAILab/Zero-To-CAD-100k",
                "uuid": "uuid-1",
                "kind": "arrow-row",
                "split": "train",
            },
            "actions": 5,
            "pointer_targets": 12,
        },
        {
            "sample_key": "key-2",
            "group_id": "group-a",
            "chunk_id": "chunk-1",
            "identity": ["zero2cad100k-train", "sample-2", "000", "v000"],
            "physical_source": {
                "dataset": "ADSKAILab/Zero-To-CAD-100k",
                "uuid": "uuid-2",
                "kind": "arrow-row",
                "split": "train",
            },
            "actions": 4,
            "pointer_targets": 10,
        },
    ]
    selection = {
        "schema": SELECTION_SCHEMA,
        "records": records,
        "fit_record_identities": [records[0]["identity"], records[1]["identity"]],
        "actions_per_epoch": 9,
        "pointer_targets_per_epoch": 22,
    }
    assert (
        validate_selection(selection, validation_ids=set(), expected_records=2)
        is selection
    )

    duplicate_cad = copy.deepcopy(selection)
    duplicate_cad["records"][1]["physical_source"]["uuid"] = "uuid-1"
    with pytest.raises(ValueError, match="distinct physical records"):
        validate_selection(duplicate_cad, validation_ids=set(), expected_records=2)

    e1_overlap = {tuple(records[0]["identity"])}
    with pytest.raises(ValueError, match="fixed E1 validation"):
        validate_selection(selection, validation_ids=e1_overlap, expected_records=2)


def test_train2k_optimizer_budget_uses_selected_action_count():
    assert optimizer_budget(10507, 8, 2) == {
        "actions_per_epoch": 10507,
        "updates_per_epoch": 1314,
        "total_updates": 2628,
    }
    with pytest.raises(ValueError, match="eight-action accumulation"):
        optimizer_budget(10507, 4, 2)


def test_train2k_native_pack_cache_is_bounded_by_archive_chunk(monkeypatch):
    identities = [
        ("zero2cad100k-train", f"sample-{i}", "000", "v000") for i in range(3)
    ]
    by_sample_dir = {f"sample-{i}": identity for i, identity in enumerate(identities)}
    rows = []
    for i, identity in enumerate(identities):
        rows.append(
            {
                "sample_dir": f"sample-{i}",
                "variant_key": "000-v000",
                "sample_key": f"key-{i}",
                "identity": list(identity),
                "group_id": "group-a",
                "chunk_id": "chunk-1" if i < 2 else "chunk-2",
                "actions": 1,
                "pointer_targets": 1,
                "physical_source": {
                    "dataset": "ADSKAILab/Zero-To-CAD-100k",
                    "uuid": f"uuid-{i}",
                    "kind": "arrow-row",
                    "split": "train",
                },
            }
        )
    selection = {"records": rows}
    corpora = {}

    class FakeCorpus:
        def __init__(self, sample_dir, variant_key):
            identity = by_sample_dir[sample_dir]
            self.records = {
                identity: type(
                    "Record",
                    (),
                    {
                        "supervision": {
                            "command": {"action_boundaries": [{"action_index": 0}]},
                            "pointer_targets": [{}],
                        }
                    },
                )()
            }
            self.active = False
            self.close_count = 0
            corpora[identity] = self

        def state_for(self, identity, action_index):
            self.active = True
            return None, None

        def close(self):
            self.active = False
            self.close_count += 1

    monkeypatch.setattr(
        "scripts.pointer_v05_train2k_data.PackagedSampleCorpus", FakeCorpus
    )
    corpus = Train2KCorpus(selection)
    corpus.state_for(identities[0], 0)
    corpus.state_for(identities[1], 0)
    assert not corpora[identities[0]].active and corpora[identities[1]].active
    corpus.state_for(identities[2], 0)
    assert corpora[identities[1]].active and corpora[identities[2]].active
    corpus.close()
    assert not any(item.active for item in corpora.values())
