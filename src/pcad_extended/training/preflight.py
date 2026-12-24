"""Strict overlay metadata gate before allocating training models."""

import argparse
import json
from pathlib import Path
from cad_mllm_workspace_paths import local_path, relocate_paths
from pcad_extended.training.train import checked_training_release, validate_config


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--metadata-only", action="store_true")
    a = p.parse_args()
    c = relocate_paths(json.loads(Path(local_path(a.config)).read_text()))
    validate_config(c)
    release = checked_training_release(c)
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
