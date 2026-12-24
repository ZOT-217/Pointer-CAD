"""Materialize selected legacy ARCADE pack records for AFS-only training reads."""

import argparse
import hashlib
import json
from pathlib import Path
import tarfile

from cadquery2crs.cq_assets.storage import (
    atomic_write_json,
    atomic_write_jsonl,
    sha256_file,
)
from cadquery2crs.pipeline.unit_runner import member_splits
from pcad_extended import CONTRACT


def stage(folder, output, keys=None):
    folder, output = folder.resolve(), output.resolve()
    archive, index = folder / "samples.tar", folder / "index.jsonl"
    receipt = json.loads((folder / "pack.json").read_text())
    if (
        sha256_file(index) != receipt["index_sha256"]
        or archive.stat().st_size != receipt["size"]
    ):
        raise ValueError("canary_pack_receipt_mismatch")
    entries = [json.loads(line) for line in index.read_text().splitlines()]
    if len(member_splits(entries)) != receipt["retained"]:
        raise ValueError("pack_count_mismatch")
    if keys is not None:
        entries = [row for row in entries if row["record_key"] in keys]
        if {row["record_key"] for row in entries} != set(keys):
            raise ValueError("missing_staged_record")
    output.mkdir(parents=True, exist_ok=False)
    staged = []
    with archive.open("rb") as stream:
        for i, row in enumerate(entries):
            if (
                row["source"] != "arcade"
                or row["contract"] != CONTRACT
                or row["status"] != "retained"
            ):
                raise ValueError("expected_retained_arcade_v3_record")
            root = output / "records" / f"{i:06d}"
            prefix = f"samples/{row['record_key']}/"

            def extract(name, ref):
                target = root / name
                if (
                    ref["member"] != prefix + name
                    or not target.resolve().is_relative_to(root)
                    or not 512 <= ref["offset"] <= receipt["size"] - ref["size"]
                ):
                    raise ValueError("invalid_pack_range_or_member")
                stream.seek(ref["offset"] - 512)
                info = tarfile.TarInfo.frombuf(stream.read(512), "utf-8", "strict")
                if (
                    info.name != ref["member"]
                    or info.size != ref["size"]
                    or not info.isfile()
                ):
                    raise ValueError("pack_header_mismatch")
                data = stream.read(info.size)
                if len(data) != info.size:
                    raise ValueError("truncated_member")
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open("xb") as out:
                    out.write(data)
                return dict(path=str(target), sha256=hashlib.sha256(data).hexdigest())

            for name, ref in row["members"].items():
                extract(name, ref)
            path = root / "supervision.json"
            sup = json.loads(path.read_text())
            if any(
                sup[k] != row[k]
                for k in ("record_key", "source", "split", "identity", "contract")
            ):
                raise ValueError("packed_supervision_identity_mismatch")
            refs = row["assets"]
            if sup["assets"] != {k: refs[k] for k in ("rgb", "pointcloud_surface")}:
                raise ValueError("packed_asset_association_mismatch")
            rgb = []
            for view in refs["rgb"]:
                loc = extract(f"view-{view['view_index']:02d}.png", view)
                rgb.append(
                    dict(
                        loc, view_index=view["view_index"], view_name=view["view_name"]
                    )
                )
            sup["assets"] = dict(
                rgb=rgb,
                pointcloud_surface=extract("surface.npz", refs["pointcloud_surface"]),
            )
            atomic_write_json(path, sup)
            entry = {k: v for k, v in row.items() if k not in ("members", "assets")}
            staged.append(
                dict(
                    entry,
                    path=str(path),
                    crs_path=str(root / "pruned-crs.json"),
                    native_path=str(root / "native"),
                    supervision_sha256=sha256_file(path),
                )
            )
    atomic_write_jsonl(output / "records.jsonl", staged)
    atomic_write_json(
        output / "complete.json",
        dict(index_sha256=receipt["index_sha256"], records=len(staged)),
    )
    return staged


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pack_root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--record-key", action="append")
    args = p.parse_args()
    print(
        json.dumps(
            {"records": len(stage(args.pack_root, args.output, args.record_key))}
        )
    )
