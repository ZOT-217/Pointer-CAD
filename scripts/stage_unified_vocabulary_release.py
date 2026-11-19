"""Stage a finalized compact release into a NEW root; never migrate shared assets.

Run manually in the remote CCI after publication. Existing CQ paths are inputs
only. No job submission, old-output cleanup, or recursive synchronization.
"""

import argparse, json, shutil, tarfile, time
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--destination", type=Path, required=True)
    p.add_argument("--code-archive", type=Path, required=True)
    a = p.parse_args()
    workspace = Path("/mnt/afs/260010167/cad-mllm-stageone-workspace")
    if (
        a.destination.parent != workspace
        or a.destination.name != "mixed500k-v3-unified-token-vocab-final-20261104"
    ):
        raise ValueError("must use isolated vocabulary release root")
    a.destination.mkdir(exist_ok=False)
    d = a.destination / "outputs/data/legacy/supervision"
    d.mkdir()
    began = time.monotonic()
    # Small explicit metadata set; no traversal of any current training dependency.
    for name in [
        "vocabulary.json",
        "contract-audit.json",
        "production-report.json",
        "compiled-locations.json",
    ] + [
        s + "/" + f
        for s in ("train", "val", "test")
        for f in ("records.jsonl", "run.json")
    ]:
        target = d / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(a.source / name, target)
    (d / "packages").mkdir()
    src = a.source / "packages/supervision.tar"
    dst = d / "packages/supervision.tar"
    with src.open("rb") as f, dst.with_suffix(".partial").open("wb") as out:
        shutil.copyfileobj(f, out, 8 << 20)
    assert dst.with_suffix(".partial").stat().st_size == src.stat().st_size
    dst.with_suffix(".partial").rename(dst)
    locations = json.loads((d / "compiled-locations.json").read_text())
    for ref in locations.values():
        ref["archive"] = str(dst)
    (d / "compiled-locations.json").write_text(
        json.dumps(locations, separators=(",", ":"))
    )
    code = a.destination / "code"
    code.mkdir()
    with tarfile.open(a.code_archive) as tar:
        tar.extractall(code, filter="data")
    for s in ("train", "val", "test"):
        shutil.copyfile(a.source / s / "complete.json", d / s / "complete.json")
    receipt = {
        "source": str(a.source),
        "destination": str(a.destination),
        "archive_bytes": dst.stat().st_size,
        "compiled_records": len(locations),
        "seconds": time.monotonic() - began,
        "existing_training_paths_modified": False,
        "training_started": False,
    }
    (a.destination / "TRANSFER.json").write_text(json.dumps(receipt, indent=2))
    print(json.dumps(receipt))


if __name__ == "__main__":
    main()
