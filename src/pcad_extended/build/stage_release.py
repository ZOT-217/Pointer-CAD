"""Materialize a verified cad-data release before using the existing PCAD trainer."""

import argparse
import hashlib
import json
from pathlib import Path

from cad_data_reader import read_asset, records
from pcad_extended import CONTRACT, VERSION
from pcad_extended.build.training_indexes import write_training_indexes
from pcad_extended.conditioning.assets import conditioning_coverage, ordered_rgb


def stage_record(root, folder, row, use_point):
    assets = row["assets"]
    label = json.loads(read_asset(root, assets["supervision"]))
    fields = ("source", "record_key", "identity", "contract", "split")
    if (
        any(label[field] != row[field] for field in fields)
        or label["contract"] != CONTRACT
        or label["format"] != VERSION
        or label["crs"] != "pruned-crs.json"
        or len(label["actions"]) != row["actions"]
    ):
        raise ValueError(f"label mismatch: {row['record_key']}")
    native = assets["native"]
    geometry = folder / "native"
    geometry.mkdir(parents=True, exist_ok=False)
    snapshots = set()
    for member in native["members"]:
        filename = Path(member["member"]).name
        if (
            filename in ("", ".", "..")
            or member["member"] != native["prefix"] + "/" + filename
        ):
            raise ValueError("invalid geometry member")
        with (geometry / filename).open("xb") as stream:
            stream.write(read_asset(root, member, archive=native["archive"]))
        snapshots.add("native/" + filename)
    actions = [*label["actions"], label["end"]]
    if any(action["snapshot"] not in snapshots for action in actions):
        raise ValueError("missing action snapshot")
    crs = folder / label["crs"]
    crs.write_bytes(read_asset(root, assets["training_crs"]))

    def save(entry, name):
        path = folder / name
        path.write_bytes(read_asset(root, entry))
        return dict(path=str(path), sha256=entry["sha256"], size=entry["size"])

    label["assets"] = dict(
        rgb=[
            dict(save(view, f"view_{index:02}.png"), view_index=index)
            for index, view in enumerate(ordered_rgb(assets["rgb"]))
        ]
    )
    if use_point:
        label["assets"]["pointcloud_surface"] = save(
            assets["pointcloud_surface"], "surface.npz"
        )
    path = folder / "supervision.json"
    data = json.dumps(label, separators=(",", ":")).encode()
    path.write_bytes(data)
    return dict(
        {field: row[field] for field in fields},
        status="retained",
        path=str(path),
        native_path=str(geometry),
        crs_path=str(crs),
        actions=row["actions"],
        action_lengths=[len(action["value_ids"]) for action in actions],
        normalization_version=label["normalization"]["version"],
        conditioning_coverage=conditioning_coverage(label["assets"]),
        supervision_sha256=hashlib.sha256(data).hexdigest(),
    )


def stage(root, indexes, output, *, use_point=False):
    output = output.resolve()
    if output.is_relative_to("/mnt/aoss") or output.is_relative_to(root.resolve()):
        raise ValueError("stage to a separate local directory")
    receipt = json.loads((indexes / "complete.json").read_bytes())
    output.mkdir(parents=True, exist_ok=False)
    staged = []
    seen = set()
    for split in ("train", "val", "test"):
        digest = hashlib.sha256()
        count = total = 0
        previous = None
        for row in records(indexes / f"{split}.jsonl.gz"):
            key = row["source"], row["record_key"]
            if row["split"] != split or key in seen or (previous and key <= previous):
                raise ValueError(f"invalid membership or order: {key}")
            previous = key
            seen.add(key)
            identity = json.dumps(
                [*key, row["actions"]], ensure_ascii=False, separators=(",", ":")
            )
            digest.update((identity + "\n").encode())
            folder = output / "records" / split / f"{count:06}"
            staged.append(stage_record(root, folder, row, use_point))
            count += 1
            total += row["actions"]
        if [count, total] != receipt["splits"][split] or digest.hexdigest() != receipt[
            "membership"
        ][split]:
            raise ValueError(f"membership mismatch: {split}")
    training = write_training_indexes(
        output, staged, "rgb-point" if use_point else "rgb"
    )
    if any(info["missing_conditioning"] for info in training["counts"].values()):
        raise ValueError("missing conditioning assets")
    (output / "complete.json").write_text(
        json.dumps(dict(format=VERSION, training=training, pilot=receipt["pilot"]))
    )
    return training["counts"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("indexes", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--with-points", action="store_true")
    args = parser.parse_args()
    print(stage(args.root, args.indexes, args.output, use_point=args.with_points))
