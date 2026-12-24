"""Current strict PCAD DDP checkpoint → free CAD rollout on one device."""

import argparse
import json
from pathlib import Path
from pcad_extended.inference.generation import (
    BN_POLICY,
    DEFAULT_MAX_ACTIONS,
    DEFAULT_MAX_TOKENS,
    DEFAULT_MAX_CONTEXT,
    checkpoint_identity,
    select_records,
    run_records,
)


def positive(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return n


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--record",
        type=Path,
        help="strict supervision; only assets/identity/transform are retained",
    )
    source.add_argument("--index", type=Path, help="training-ready record index")
    source.add_argument(
        "--inputs", type=Path, help="sanitized shard emitted by pcad_infer_parallel"
    )
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--model", type=Path)
    p.add_argument("--point-weights", type=Path)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--keys-json", type=Path)
    p.add_argument("--max-records", type=positive)
    p.add_argument("--max-actions", type=positive, default=DEFAULT_MAX_ACTIONS)
    p.add_argument("--max-tokens", type=positive, default=DEFAULT_MAX_TOKENS)
    p.add_argument("--max-context", type=positive, default=DEFAULT_MAX_CONTEXT)
    p.add_argument("--resume", action="store_true")
    p.add_argument(
        "--config", type=Path, help="frozen parent configuration for a prepared shard"
    )
    return p


def configuration(a):
    return dict(
        checkpoint=checkpoint_identity(a.checkpoint),
        bn_policy=BN_POLICY,
        model=str(a.model.resolve()) if a.model else None,
        point_weights=str(a.point_weights.resolve()) if a.point_weights else None,
        max_actions=a.max_actions,
        max_tokens=a.max_tokens,
        max_context=a.max_context,
        selection=dict(
            index=str(a.index.resolve()) if a.index else None,
            record=str(a.record.resolve()) if a.record else None,
            keys=json.loads(a.keys_json.read_text()) if a.keys_json else None,
            max_records=a.max_records,
        ),
        decoder="strict-free-greedy-hybrid-cache-v1",
    )


def main():
    a = parser().parse_args()
    if a.inputs:
        if not a.config or a.keys_json or a.max_records:
            raise ValueError("prepared_shard_requires_config")
        records = [
            json.loads(line)
            for line in a.inputs.read_text().splitlines()
            if line.strip()
        ]
        cfg = json.loads(a.config.read_text())["inference"]
        if checkpoint_identity(a.checkpoint) != cfg["checkpoint"]:
            raise ValueError("shard_checkpoint_mismatch")
    else:
        if a.config:
            raise ValueError("config_only_for_prepared_shard")
        records = select_records(
            a.index, a.record, max_records=a.max_records, keys_json=a.keys_json
        )
        cfg = configuration(a)
    print(
        json.dumps(
            run_records(records, a.output, cfg, device=a.device, resume=a.resume)
        )
    )


if __name__ == "__main__":
    main()
