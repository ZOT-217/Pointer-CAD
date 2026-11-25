"""Publish completed regeneration products to a new isolated AOSS prefix."""

import argparse, json, shutil
from pathlib import Path

DESTINATION = Path(
    "/mnt/aoss/cad-mllm-stageone/derived/pcad-extended-v1.1/regenerated-01"
)


def publish(final, output):
    if output.resolve() != DESTINATION:
        raise ValueError("publication_is_confined_to_regenerated_01")
    complete = json.loads((final / "complete.json").read_text())
    if complete["format"] != "pcad-extended-v1.1":
        raise ValueError("wrong_derived_format")
    output.mkdir(parents=True, exist_ok=False)
    (output / "indexes").mkdir()
    copied = {}
    for split in ("train", "val", "test"):
        # The primary product includes valid CRS even when training filters it.
        with (final / f"{split}_pruned_json.jsonl").open() as stream:
            for i, line in enumerate(stream):
                row = json.loads(line)
                source = Path(row["crs_path"]).parent
                relative = Path("records") / split / f"{i:06d}"
                shutil.copytree(source, output / relative)
                copied[(row["source"], row["record_key"])] = relative
        for suffix in ("pruned_json", "native", "records"):
            with (
                (output / "indexes" / f"{split}_{suffix}.jsonl").open("x") as target,
                (final / f"{split}_{suffix}.jsonl").open() as stream,
            ):
                for line in stream:
                    row = json.loads(line)
                    relative = copied[(row["source"], row["record_key"])]
                    for key, name in (
                        ("path", "supervision.json"),
                        ("crs_path", "pruned-crs.json"),
                        ("native_path", "native"),
                    ):
                        if row.get(key):
                            row[key] = str(relative / name)
                    target.write(json.dumps(row) + "\n")
    for name in ("report.json", "filtered.jsonl"):
        shutil.copyfile(final / name, output / name)
    (output / "complete.json").write_text(json.dumps(complete, indent=2))
    print(
        json.dumps(
            {"published_pruned_records": len(copied), "destination": str(output)}
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--final", type=Path, required=True)
    p.add_argument("--output", type=Path, default=DESTINATION)
    a = p.parse_args()
    publish(a.final, a.output)
