"""Write separate strict-contract overlays for explicitly selected records."""

import argparse
import json
from pathlib import Path
from pcad_extended.repair import repair_record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--records", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--conditioning", type=Path, help="JSON list of matched canonical RGB/PC rows"
    )
    args = parser.parse_args()
    conditioning = {}
    if args.conditioning:
        conditioning = {
            (r["source"], r["record_key"]): r
            for r in json.loads(args.conditioning.read_text())
        }
    args.output.mkdir(parents=True, exist_ok=False)
    results = []
    for i, path in enumerate(args.records):
        root = path.parent if path.is_file() else path
        record = json.loads((root / "supervision.json").read_text())
        canonical = (
            conditioning[(record["source"], record["record_key"])]
            if args.conditioning
            else None
        )
        destination = args.output / f"{i:06d}"
        receipt = repair_record(root, destination, canonical)
        results.append(
            {
                "path": str((destination / "supervision.json").resolve()),
                "record_key": record["record_key"],
                "source": record["source"],
                "split": record["split"],
                "actions": len(record["actions"]),
                "status": "retained",
                **receipt,
            }
        )
    (args.output / "records.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
