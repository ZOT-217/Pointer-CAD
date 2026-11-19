#!/usr/bin/env python3
"""Read-only CPU preflight for the fixed B4 scale-up inputs."""

from __future__ import annotations

from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from torch.utils.data import DataLoader
from transformers import AutoProcessor
from models.crs_pointercad import (
    CandidateView,
    FrozenCandidateKey,
    PointerType,
    Stage2QwenCollator,
)
from models.crs_pointercad.training_v05 import action_inputs_v05
from scripts.pointer_v05_scaleup_common import (
    MODEL,
    ROOT,
    ShardedCorpus,
    load,
    stage_records,
    validate_index,
)
from scripts.train_pointer_v05_scaleup import fixed_examples


def inspect_one(corpus, key, action, collator):
    supervision = corpus.records[key].supervision
    sequence = corpus.collate_record(key, collator)
    if sequence.image_grid_thw.shape[0] != 8 or not bool(sequence.attention_mask.all()):
        raise ValueError("eight-view model input invalid")
    state, brep = corpus.state_for(key, action)
    ids, mask, local = action_inputs_v05(sequence, action)
    targets = [
        target for target in sequence.pointer_positions if target.action_index == action
    ]
    for target in targets:
        source = supervision["pointer_targets"][target.source_index]
        bank = CandidateView(state).bank(PointerType("PTR_" + source["kind"]))
        expected = tuple(
            FrozenCandidateKey.from_dict(candidate["key"])
            for candidate in supervision["candidate_banks"][source["candidate_bank"]][
                "candidates"
            ]
        )
        if tuple(
            bank.index_to_external(i) for i in range(len(bank))
        ) != expected or bank.index_to_external(
            source["target_index"]
        ) != FrozenCandidateKey.from_dict(source["target_candidate"]):
            raise ValueError("certified target index differs from model bank")
        if not 0 <= local(target.model_position) < ids.shape[1]:
            raise ValueError("pointer prediction site outside action tokens")
    result = {
        "identity": key,
        "action": action,
        "pointer_slots": len(targets),
        "input_tokens": ids.shape[1],
        "image_grid": sequence.image_grid_thw.tolist(),
        "brep_face_shape": list(brep.face_features.shape),
        "brep_edge_shape": list(brep.edge_features.shape),
    }
    return result


def main():
    index = validate_index()
    micro = load(ROOT / "config/pointer_v05_scaleup/microfit.json")
    if not 16 <= micro["pointer_targets"] <= 32 or len(micro["actions"]) < 2:
        raise ValueError("microfit manifest does not meet target count")
    train = stage_records(index, "train512")
    pilot = stage_records(index, "pilot128")
    validation = {
        tuple(row["identity"]) for row in index["records"] if row["phase"] == "heldout"
    }
    micro_ids = stage_records(index, "microfit")
    if (
        len(train) != 512
        or len(pilot) != 128
        or len(validation) != 128
        or not pilot <= train
        or not micro_ids <= train
        or train & validation
    ):
        raise ValueError("stage identity isolation failed")
    all_ids = train | validation
    corpus = ShardedCorpus(
        index, all_ids, ROOT / "outputs/read-only-preflight", read_only=True
    )
    if set(corpus.records) != all_ids:
        raise ValueError("B4 reader did not load all 640 certified B3 records")
    grammar_vocabulary = None
    for row in index["records"]:
        key = tuple(row["identity"])
        supervision = corpus.records[key].supervision
        vocabulary = tuple(supervision["grammar_vocabulary"])
        if grammar_vocabulary is None:
            grammar_vocabulary = vocabulary
        elif vocabulary != grammar_vocabulary:
            raise ValueError(f"grammar vocabulary differs across B3 shards: {key}")
        if (
            len(supervision["command"]["action_boundaries"]) != row["actions"]
            or len(supervision["pointer_targets"])
            != row["target_counts"]["pointer_targets"]
            or key not in corpus.images.entries
        ):
            raise ValueError(f"B3 supervision or certified image index differs: {key}")
        for target in supervision["pointer_targets"]:
            bank = supervision["candidate_banks"][target["candidate_bank"]][
                "candidates"
            ]
            if (
                not 0 <= target["target_index"] < len(bank)
                or bank[target["target_index"]]["key"] != target["target_candidate"]
            ):
                raise ValueError(f"B3 target escapes its exact CandidateBank: {key}")
    processor = AutoProcessor.from_pretrained(
        MODEL, local_files_only=True, use_fast=False
    )
    samples = []
    for label, key, action in (
        (
            "microfit",
            tuple(micro["actions"][0]["identity"]),
            micro["actions"][0]["action_index"],
        ),
        ("pilot128", sorted(pilot)[-1], None),
        ("validation", sorted(validation)[0], None),
    ):
        supervision = corpus.records[key].supervision
        grammar = {
            token: i for i, token in enumerate(supervision["grammar_vocabulary"])
        }
        collator = Stage2QwenCollator(
            processor, grammar_vocabulary=grammar, stage2_conditioning="multiview_vlm"
        )
        if action is None:
            actions = supervision["command"]["action_boundaries"]
            action = next(
                (
                    r["action_index"]
                    for r in actions
                    if any(
                        p["action_index"] == r["action_index"]
                        for p in supervision["pointer_targets"]
                    )
                ),
                actions[0]["action_index"],
            )
        sample = next(
            iter(
                DataLoader(
                    [(key, action)],
                    batch_size=1,
                    num_workers=0,
                    collate_fn=lambda batch: inspect_one(corpus, *batch[0], collator),
                )
            )
        )
        samples.append({"stage": label, "dataloader_iteration": "PASS", **sample})
    target_counts = defaultdict(Counter)
    operation_counts = defaultdict(Counter)
    for row in index["records"]:
        bucket = "validation" if row["split"] == "validation" else "train"
        for kind, count in row["target_counts"].items():
            target_counts[bucket][kind] += count
        operation_counts[bucket][row["record_id"]] += row["actions"]
    fixed_pilot = fixed_examples(corpus, pilot)
    fixed_validation = fixed_examples(corpus, validation)

    def fixed_coverage(examples):
        kinds = Counter()
        for key, action in examples:
            kinds.update(
                target["kind"]
                for target in corpus.records[key].supervision["pointer_targets"]
                if target["action_index"] == action
            )
        return {"actions": len(examples), "pointer_targets": dict(kinds)}

    summary = {
        "status": "PASS",
        "gpu_runtime": "PENDING_USER_LAUNCHED_ACP_SMOKE",
        "usable_b3": {
            "train": len(train),
            "pilot": len(pilot),
            "validation": len(validation),
        },
        "actions": {
            name: sum(
                row["actions"]
                for row in index["records"]
                if (
                    row["split"] == "train"
                    if name == "train512"
                    else row["phase"] == "pilot128"
                    if name == "pilot128"
                    else row["phase"] == "heldout"
                )
            )
            for name in ("train512", "pilot128", "validation")
        },
        "pointer_targets": {
            bucket: dict(counts) for bucket, counts in target_counts.items()
        },
        "action_counts": {
            bucket: sum(counts.values()) for bucket, counts in operation_counts.items()
        },
        "microfit_pointer_targets": micro["pointer_targets"],
        "model_input_checks": samples,
        "fixed_evaluation": {
            "train_pilot128": fixed_coverage(fixed_pilot),
            "validation128": fixed_coverage(fixed_validation),
        },
    }
    print(json.dumps(summary, sort_keys=True))
    corpus.close()


if __name__ == "__main__":
    main()
