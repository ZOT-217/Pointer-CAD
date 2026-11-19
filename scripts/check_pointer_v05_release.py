#!/usr/bin/env python3
"""Read-only B3 verification bridge, run in B3's Python environment.

The VLM runtime is Python 3.9; B3 uses Python 3.11. This invokes the accepted
reader and validators rather than porting their semantic resolution to VLM.
No CAD execution, publication or corpus discovery takes place here.
"""

import argparse
import json
from pathlib import Path
import sys

B3_COMMIT = "88bc60c134c30ae131bb8bcf1be9c17f8d7c3e27"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("b3-source", "corpus-root", "anchors", "release", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--expected-b3-commit", default=B3_COMMIT)
    args = p.parse_args()
    sys.path.insert(0, str(args.b3_source / "src"))
    from cadquery2crs.supervision.native_v2_evidence import (
        AdmissionAnchor,
        verify_native_v2_record,
        file_sha256,
    )
    from cadquery2crs.supervision.native_v2_overlay_release import (
        deserialize_release_manifest,
        verify_native_v2_overlay_release,
    )
    from cadquery2crs.supervision.serialization_v05 import (
        canonical_bytes_v05,
        load_json_v05,
    )

    manifest = deserialize_release_manifest(args.release / "manifest.json")
    if manifest.compiler.source_commit != args.expected_b3_commit:
        raise ValueError(
            "release compiler differs from the explicitly accepted B3 commit"
        )
    for name, checksum in manifest.compiler.source_files:
        if file_sha256(args.b3_source / "src/cadquery2crs" / name) != checksum:
            raise ValueError(f"B3 verifier implementation differs from release: {name}")
    anchors = load_json_v05(args.anchors)
    if anchors.get("schema") != "native-v2-b3-pinned-evidence-v1":
        raise ValueError("unsupported trusted A-anchor inventory")
    by_id = {row["anchor"]["record_id"]: row for row in anchors["certified"]}
    if len(by_id) != len(anchors["certified"]):
        raise ValueError("duplicated trusted admission anchors")
    records, result = [], []
    for entry in manifest.entries:
        row = by_id[entry.record_id]
        relative = Path(row["record_path"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("anchor path escapes Native corpus")
        root = args.corpus_root / relative
        evidence = verify_native_v2_record(
            root, anchor=AdmissionAnchor.from_dict(row["anchor"])
        )
        records.append(evidence)
        result.append(
            {
                "record_id": entry.record_id,
                "root": str(root.resolve()),
                "identity": entry.identity,
                "execution_id": evidence.execution_id,
                "conditioning": evidence.metadata["conditioning"],
            }
        )
        print(json.dumps({"verified_native_record": entry.record_id}), flush=True)
    verify_native_v2_overlay_release(args.release, records)
    report = {
        "schema": "pointer-v05-consumer-verification-v1",
        "b3_commit": args.expected_b3_commit,
        "release_sha256": file_sha256(args.release / "manifest.json"),
        "anchors_sha256": file_sha256(args.anchors),
        "records": result,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(canonical_bytes_v05(report))
    print(
        json.dumps({"verified_release": manifest.release_id, "records": len(result)}),
        flush=True,
    )


if __name__ == "__main__":
    main()
