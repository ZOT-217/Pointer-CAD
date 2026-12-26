"""Prepare a local image experiment without launching training."""

import argparse
import json
from pathlib import Path


def prepare(data, model, output, gpus=4):
    if type(gpus) is not int or gpus not in (1, 2, 4):
        raise ValueError("gpus must be 1, 2 or 4")
    data = data.resolve()
    model = model.resolve()
    output = output.resolve()
    if not all(path.is_relative_to("/mnt/afs") for path in (data, model, output)):
        raise ValueError("training requires local AFS paths")
    if not (model / "config.json").is_file():
        raise FileNotFoundError(model / "config.json")
    receipt = json.loads((data / "complete.json").read_bytes())
    indexes = data / "training-ready"
    examples = {}
    with (indexes / "train_records.jsonl").open() as stream:
        for row in map(json.loads, stream):
            examples.setdefault(
                row["source"],
                dict(source=row["source"], record_key=row["record_key"], action=0),
            )
    if not examples or not receipt["training"]["counts"]["val"]["ready"]:
        raise ValueError("nonempty training and validation sets required")
    output.mkdir(parents=True, exist_ok=False)
    (output / "aoss").mkdir()
    (output / "local-asset-map.json").write_text(json.dumps(dict(files={}, ranges={})))
    selection = output / "smoke-selection.json"
    selection.write_text(json.dumps(list(examples.values()), indent=2))
    config = dict(
        batch_actions=2,
        batch_max_native_entities=1024,
        batch_max_padded_tokens=2304,
        cache_frozen_conditioning=True,
        contract="strict-sketch-frame-v3-angle-codebook",
        epochs=3,
        format="pcad-extended-v1.1",
        full_validation="each_epoch",
        global_actions_per_update=16,
        grad_accumulation=16 // gpus,
        lambda_pointer=1,
        learning_rate=0.0001,
        lora_learning_rate=1e-5,
        max_action_tokens=20992,
        micro_batch=1,
        modality="image",
        model=str(model),
        native_bf16=True,
        performance_revision="record-cache-batch2-20261108",
        point_weights=None,
        release_root=str(data),
        require_fast_path=True,
        require_local_assets=True,
        sampler="record_shuffle_contiguous_actions_v1",
        save_every=500,
        seed=20261206,
        smoke_selection=str(selection),
        training_indexes=str(indexes),
        training_metrics="loss",
        validation_every=500,
        validation_sample_actions=256,
        vocabulary_size=1120,
        world_size=gpus,
        action_history=True,
        depth_weight=1,
        entity_prefix=True,
        full_validation_every=5000,
    )
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--gpus", type=int, choices=(1, 2, 4), default=4)
    args = parser.parse_args()
    prepare(args.data, args.model, args.output, args.gpus)
