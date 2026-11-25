"""Strict overlay metadata gate before allocating training models."""

import argparse, json
from pathlib import Path
from pcad_extended.training.data import FinalRelease
from pcad_extended.training.train import validate_config


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--metadata-only", action="store_true")
    a = p.parse_args()
    c = json.loads(a.config.read_text())
    validate_config(c)
    release = FinalRelease(
        c["release_root"], c["training_indexes"], use_point=bool(c.get("point_weights"))
    )
    print(
        json.dumps(
            {
                "counts": release.counts,
                "expected_updates": 3 * release.updates_per_epoch,
                "fingerprint": release.fingerprint,
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
