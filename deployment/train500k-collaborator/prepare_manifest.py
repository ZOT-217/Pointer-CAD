#!/usr/bin/env python3
"""Prepare explicit Train500K collaborator file lists and the selected E1 image subset."""

from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

AFS_ROOT = Path("/mnt/afs/L202500475")
REPO = AFS_ROOT / "Pointer-CAD-bplus-v06-train500k-actions-20261026"
EXPERIMENT = AFS_ROOT / "experiment/pointer-v06-bplus-train500k-zero-balanced-20261027"
MODEL = AFS_ROOT / "outputs/model/base/Qwen2.5-VL-3B-Instruct"
DEPLOYMENT = (
    AFS_ROOT / "runtime/deployments/pointer-v06-zero-balanced-collaborator-20261027"
)
WORKSPACE = Path("/mnt/afs/260010167/cad-mllm-stageone-workspace/zero-balanced-500k")
EXPECTED_COMMIT = "abbb85827259a6c6a1366902b9a22ecc43461200"
SOURCE_HASH_PATHS = (
    "scripts/train_pointer_v06_ddp.py",
    "scripts/pointer_v05_ddp.py",
    "scripts/pointer_v06_batching.py",
    "models/brep_embed.py",
    "scripts/train_pointer_v05_scaleup.py",
    "scripts/pointer_v05_scaleup_common.py",
    "scripts/train_provisional_v2_vlm.py",
    "scripts/train_pointer_v05_vlm.py",
    "scripts/pointer_v05_continuation.py",
    "scripts/prepare_pointer_v06_train2k.py",
    "scripts/prepare_pointer_v06_train8k.py",
)
ENTRY_MODULES = (
    "scripts.train_pointer_v06_ddp",
    "scripts.benchmark_pointer_v06_batch2_ddp",
    "scripts.evaluate_pointer_v06_fixed_e1",
)


def require(condition: bool, message: str):
    if not condition:
        raise ValueError(message)


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def runtime_code_files(repo: Path) -> set[Path]:
    modules = {}
    for path in [
        *repo.glob("*.py"),
        *(repo / "cadmodel").glob("*.py"),
        *(repo / "scripts").glob("*.py"),
        *(repo / "models").rglob("*.py"),
    ]:
        if ".git" in path.parts:
            continue
        relative = path.relative_to(repo)
        name = (
            ".".join(relative.parent.parts)
            if relative.name == "__init__.py"
            else ".".join(relative.with_suffix("").parts)
        )
        modules[name] = relative

    pending, seen = list(ENTRY_MODULES), set()
    while pending:
        module = pending.pop()
        if module in seen or module not in modules:
            continue
        seen.add(module)
        relative = modules[module]
        tree = ast.parse(
            (repo / relative).read_text(encoding="utf-8"), filename=str(relative)
        )
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                candidates = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                if node.level:
                    package = (
                        module
                        if relative.name == "__init__.py"
                        else module.rpartition(".")[0]
                    )
                    base = importlib.util.resolve_name(
                        "." * node.level + (node.module or ""), package
                    )
                else:
                    base = node.module or ""
                candidates = [
                    base,
                    *(f"{base}.{alias.name}" for alias in node.names if base),
                ]
            else:
                continue
            pending.extend(
                item for item in candidates if item in modules and item not in seen
            )

    result = {modules[name] for name in seen}
    result.update(Path(name) for name in SOURCE_HASH_PATHS)
    result.update(
        path.relative_to(repo) for path in (repo / "models/crs_pointercad").glob("*.py")
    )
    result.update(
        path
        for path in (Path("models/__init__.py"), Path("scripts/__init__.py"))
        if (repo / path).is_file()
    )
    return {path for path in result if (repo / path).is_file()}


def selected_metadata(path: Path):
    result = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            result[row["sample_key"]] = (
                int(row["overlay_bytes"]),
                int(row["native_pack_bytes"]),
            )
    return result


def extract_e1_images(args):
    from PIL import Image

    selection = read_json(args.experiment / "data/selection.json")
    rows = selection["validation_records"]
    require(len(rows) == 128, "expected the frozen 128-record E1 set")
    indexes = {row["image_index"] for row in rows}
    roots = {row["arrow_root"] for row in rows}
    require(
        len(indexes) == len(roots) == 1, "E1 rows must share one frozen Arrow source"
    )

    sys.path.insert(0, str(args.repo_root))
    from models.crs_pointercad.images import Zero2CADArrowImageProvider

    provider = Zero2CADArrowImageProvider(next(iter(indexes)), next(iter(roots)))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    entries = []
    for row in rows:
        identity = tuple(row["identity"])
        record_id = row["record_id"]
        images = provider.images_for(identity)
        require(len(images) == 8, f"E1 record {record_id} does not have eight views")
        (args.output_dir / record_id).mkdir(parents=True, exist_ok=True)
        views = []
        for index, image in enumerate(images):
            locator = f"{record_id}/view_{index:02d}.png"
            path = args.output_dir / locator
            image.save(path, format="PNG")
            with Image.open(path) as saved:
                require(
                    saved.convert("RGB").tobytes() == image.tobytes(),
                    f"E1 image pixel values changed during PNG extraction: {record_id}/{index}",
                )
            views.append(
                {
                    "view_index": index,
                    "locator": locator,
                    "source": "upstream_original",
                    "width": image.width,
                    "height": image.height,
                }
            )
        entries.append({"corpus_identity": list(identity), "views": views})

    manifest = {"format": "stage2-eight-view-images-v1", "entries": entries}
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, sort_keys=True) + "\n", encoding="utf-8"
    )
    image_bytes = sum(path.stat().st_size for path in args.output_dir.rglob("*.png"))
    print(
        json.dumps(
            {
                "records": len(entries),
                "views": len(entries) * 8,
                "png_bytes": image_bytes,
                "manifest": str(args.output_dir / "manifest.json"),
            },
            sort_keys=True,
        )
    )


def build(args):
    repo, experiment, model, aoss = (
        args.repo_root,
        args.experiment,
        args.model_root,
        args.aoss_root,
    )
    deployment, workspace = args.deployment_root, args.workspace_root
    selection_path = experiment / "data/selection.json"
    selection = read_json(selection_path)
    config = read_json(repo / "config/pointer_v06_zero_balanced.json")
    require(
        selection["selection_purpose"] == "full_train500k_actions",
        "wrong selection purpose",
    )
    require(
        len(selection["records"]) == 25496 and selection["actions_per_epoch"] == 500003,
        "frozen Train500K counts differ",
    )
    require(
        len(selection["development_records"]) == 512
        and len(selection["validation_records"]) == 128,
        "frozen Dev/E1 sizes differ",
    )
    if config.get("selection_sha256"):
        require(
            sha256(selection_path) == config["selection_sha256"],
            "selection hash differs from config",
        )
    e1_manifest_path = args.e1_images / "manifest.json"
    require(e1_manifest_path.is_file(), "run extract-e1-images before build")
    e1_manifest = read_json(e1_manifest_path)
    require(len(e1_manifest.get("entries", [])) == 128, "E1 image subset is incomplete")

    old = AFS_ROOT / "experiment/pointer-v06-bplus-train500k-actions-20261026"
    metadata = selected_metadata(old / "data/selected-metadata.jsonl")
    cached_native = {
        r["key"]: r["native_pack_bytes"]
        for r in map(
            json.loads, (experiment / "data/selected-native-metadata.jsonl").open()
        )
    }
    for item in map(json.loads, (experiment / "data/candidate-features.jsonl").open()):
        key = item["key"]
        if key not in metadata and key in cached_native:
            metadata[key] = (item["overlay_bytes"], cached_native[key])
    wanted = {
        r["sample_key"] for r in selection["records"] + selection["development_records"]
    }
    metadata = {k: v for k, v in metadata.items() if k in wanted}
    train_dev = selection["records"] + selection["development_records"]
    require(len(metadata) == len(train_dev) == 26008, "selected metadata count differs")
    require(
        {row["sample_key"] for row in train_dev} == set(metadata),
        "selected metadata membership differs",
    )

    efs_paths: set[str] = set()
    aoss_paths: set[str] = set()
    overlay_bytes = native_bytes = e1_overlay_bytes = e1_pack_bytes = 0
    relocated = {}

    def add_afs(path: Path):
        absolute = path.absolute()
        require(
            absolute.is_relative_to(AFS_ROOT),
            f"AFS path escapes primary root: {absolute}",
        )
        require(absolute.is_file(), f"missing selected AFS file: {absolute}")
        efs_paths.add(absolute.relative_to(AFS_ROOT).as_posix())

    def add_aoss(path: Path):
        absolute = path.absolute()
        require(
            absolute.is_relative_to(aoss),
            f"AOSS path escapes configured root: {absolute}",
        )
        relative = absolute.relative_to(aoss)
        aoss_paths.add(relative.as_posix())
        return relative

    for rows in (selection["records"], selection["development_records"]):
        for row in rows:
            identity = tuple(row["identity"])
            overlay = Path(selection["overlay_root"]) / row["overlay"]
            add_afs(overlay)
            overlay_bytes += metadata[row["sample_key"]][0]
            native_record, image_manifest = (
                Path(row["native_record"]),
                Path(row["image_manifest"]),
            )
            native_rel = add_aoss(native_record)
            add_aoss(native_record.with_name("record.pack"))
            image_rel = add_aoss(image_manifest)
            native_bytes += metadata[row["sample_key"]][1]
            relocated[identity] = {
                "native_record": str(workspace / "assets/aoss" / native_rel),
                "image_manifest": str(workspace / "assets/aoss" / image_rel),
            }

    e1_identities = {
        tuple(entry["corpus_identity"]) for entry in e1_manifest["entries"]
    }
    for row in selection["validation_records"]:
        identity = tuple(row["identity"])
        overlay = Path(selection["overlay_root"]) / row["overlay"]
        native_record = Path(row["native_record"])
        pack = native_record.with_name("record.pack")
        add_afs(overlay)
        add_afs(native_record)
        add_afs(pack)
        e1_overlay_bytes += overlay.stat().st_size
        e1_pack_bytes += pack.stat().st_size
        require(identity in e1_identities, f"E1 image subset lacks {row['record_id']}")
        relocated[identity] = {
            "native_record": str(
                workspace / "assets/efs" / native_record.relative_to(AFS_ROOT)
            ),
            "image_manifest": str(
                workspace
                / "assets/efs"
                / args.e1_images.relative_to(AFS_ROOT)
                / "manifest.json"
            ),
            "image_source": "canonical_render",
        }

    deployment.mkdir(parents=True, exist_ok=True)
    derived_dir = deployment / "outputs/data/builds"
    derived_dir.mkdir(parents=True, exist_ok=True)

    def derive(document):
        for key in (
            "records",
            "development_records",
            "validation_records",
            "test_records",
        ):
            for row in document.get(key, []):
                paths = relocated.get(tuple(row["identity"]))
                if paths is None:
                    continue
                original_overlay = Path(selection["overlay_root"]) / row["overlay"]
                row["overlay"] = str(
                    original_overlay.relative_to(AFS_ROOT / "experiment")
                )
                row["native_record"] = paths["native_record"]
                row["image_manifest"] = paths["image_manifest"]
                if "image_source" in paths:
                    row["image_source"] = paths["image_source"]
                    row.pop("image_index", None)
                    row.pop("arrow_root", None)
        document["overlay_root"] = str(workspace / "assets/efs/experiments")
        document["collaborator_deployment"] = {
            "source_selection_sha256": sha256(selection_path),
            "source_code_commit": EXPECTED_COMMIT,
            "e1_images": "pixel-preserving PNG extraction from frozen fixed_arrow rows",
        }
        return document

    derived_selection_path = derived_dir / "selection.json"
    derived_selection_path.write_text(
        json.dumps(derive(json.loads(json.dumps(selection))), sort_keys=True) + "\n",
        encoding="utf-8",
    )
    smoke = read_json(experiment / "data/nccl-smoke-selection.json")
    derived_smoke_path = derived_dir / "nccl-smoke-selection.json"
    derived_smoke_path.write_text(
        json.dumps(derive(smoke), sort_keys=True) + "\n", encoding="utf-8"
    )

    for relative in runtime_code_files(repo):
        add_afs(repo / relative)
    for relative in (
        Path("config/pointer_v06_zero_balanced.json"),
        Path("config/pointer_v06_zero_balanced_ddp4.sh"),
        Path("config/pointer_v06_zero_balanced_nccl_smoke.sh"),
        Path("config/pointer_v06_zero_balanced_evaluate.sh"),
        Path("deployment/train500k-collaborator/model-path.patch"),
        Path("deployment/train500k-collaborator/prepare_manifest.py"),
        Path("deployment/train500k-collaborator/README.md"),
    ):
        add_afs(repo / relative)
    for helper in (repo / "deployment/train500k-collaborator").iterdir():
        if helper.is_file() and helper.suffix in {".py", ".sh"}:
            add_afs(helper)
    for relative in (
        "selection.json",
        "nccl-smoke-selection.json",
        "nccl-smoke-workload.json",
    ):
        add_afs(experiment / "data" / relative)
    add_afs(derived_selection_path)
    add_afs(derived_smoke_path)
    add_afs(e1_manifest_path)
    for image in args.e1_images.rglob("*.png"):
        add_afs(image)
    for path in model.glob("*"):
        if path.is_file():
            add_afs(path)

    efs_list, aoss_list = deployment / "efs.list0", deployment / "aoss.list0"
    efs_paths.update(
        {
            efs_list.relative_to(AFS_ROOT).as_posix(),
            aoss_list.relative_to(AFS_ROOT).as_posix(),
            (deployment / "inventory.json").relative_to(AFS_ROOT).as_posix(),
        }
    )
    efs_list.write_bytes(
        b"\0".join(item.encode() for item in sorted(efs_paths)) + b"\0"
    )
    aoss_list.write_bytes(
        b"\0".join(item.encode() for item in sorted(aoss_paths)) + b"\0"
    )
    summary = {
        "schema": "pointer-v06-train500k-collaborator-transfer-v1",
        "source_code_commit": EXPECTED_COMMIT,
        "source_selection_sha256": sha256(selection_path),
        "training_records": len(selection["records"]),
        "training_actions": selection["actions_per_epoch"],
        "internal_dev_records": len(selection["development_records"]),
        "fixed_e1_records": 128,
        "train_dev_overlay_bytes": overlay_bytes,
        "train_dev_native_pack_bytes": native_bytes,
        "e1_overlay_bytes": e1_overlay_bytes,
        "e1_native_pack_bytes": e1_pack_bytes,
        "canonical_image_manifests": len({row["image_manifest"] for row in train_dev}),
        "canonical_image_views": 8 * len(train_dev),
        "aoss_file_entries": len(aoss_paths),
        "primary_afs_file_entries": len(efs_paths),
        "e1_image_png_bytes": sum(
            path.stat().st_size for path in args.e1_images.rglob("*.png")
        ),
        "runtime_code_files": len(runtime_code_files(repo)),
        "efs_file_list": str(efs_list),
        "aoss_file_list": str(aoss_list),
        "deployment_selection": str(derived_selection_path),
        "deployment_smoke_selection": str(derived_smoke_path),
        "workspace_root": str(workspace),
    }
    (deployment / "inventory.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, sort_keys=True))


def list_canonical_views(args):
    workspace_assets = args.workspace_root / "assets/aoss"
    selection = read_json(args.selection)
    rows = selection["records"] + selection["development_records"]
    require(len(rows) == 26008, "expected the full Train500K + Internal Dev selection")
    paths = set()
    for row in rows:
        manifest_path = Path(row["image_manifest"])
        require(
            manifest_path.is_relative_to(workspace_assets),
            "relocated image manifest escapes AOSS tree",
        )
        manifest = read_json(manifest_path)
        entries = [
            entry
            for entry in manifest["entries"]
            if tuple(entry["corpus_identity"]) == tuple(row["identity"])
        ]
        require(
            len(entries) == 1 and len(entries[0]["views"]) == 8,
            f"selected identity lacks eight views: {row['sample_key']}",
        )
        for view in entries[0]["views"]:
            locator = Path(view["locator"])
            require(
                not locator.is_absolute() and ".." not in locator.parts,
                "image locator escapes manifest root",
            )
            image_path = (manifest_path.parent / locator).resolve()
            require(
                image_path.is_relative_to(workspace_assets),
                "image path escapes AOSS tree",
            )
            paths.add(image_path.relative_to(workspace_assets).as_posix())
    require(len(paths) == len(rows) * 8, "selected image view paths are duplicated")
    list_path = args.workspace_root / "transfer/canonical-views.list0"
    list_path.parent.mkdir(parents=True, exist_ok=True)
    list_path.write_bytes(b"\0".join(item.encode() for item in sorted(paths)) + b"\0")
    print(
        json.dumps(
            {"records": len(rows), "views": len(paths), "list": str(list_path)},
            sort_keys=True,
        )
    )


def measure_assets(args):
    """Stat only selected objects; resume per-record results without reading packs."""
    from concurrent.futures import ThreadPoolExecutor

    selection = read_json(args.experiment / "data/selection.json")
    rows = selection["records"] + selection["development_records"]
    require(
        len(rows) == 26008 and selection["actions_per_epoch"] == 500003,
        "wrong Balanced500K",
    )
    args.deployment_root.mkdir(parents=True, exist_ok=True)
    cache = args.deployment_root / "aoss-record-sizes.jsonl"
    done = (
        {r["key"]: r for r in map(json.loads, cache.open())} if cache.exists() else {}
    )

    def inspect(row):
        manifest = Path(row["image_manifest"])
        native = Path(row["native_record"])
        entries = [
            e
            for e in read_json(manifest)["entries"]
            if e["corpus_identity"] == row["identity"]
        ]
        require(
            len(entries) == 1 and len(entries[0]["views"]) == 8,
            "image identity mismatch",
        )
        files = [native, native.with_name("record.pack"), manifest]
        for view in entries[0]["views"]:
            locator = Path(view["locator"])
            require(
                not locator.is_absolute() and ".." not in locator.parts,
                "escaping image path",
            )
            files.append(manifest.parent / locator)
        result = []
        for path in files:
            require(path.is_relative_to(args.aoss_root), "source outside AOSS")
            size = path.stat().st_size
            require(size > 0, f"empty asset: {path}")
            result.append(dict(path=str(path.relative_to(args.aoss_root)), bytes=size))
        return dict(key=row["sample_key"], files=result)

    pending = [r for r in rows if r["sample_key"] not in done]
    with cache.open("a") as out, ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i, result in enumerate(pool.map(inspect, pending)):
            done[result["key"]] = result
            out.write(json.dumps(result, sort_keys=True) + "\n")
            if i % 250 == 0:
                out.flush()
                print(
                    json.dumps(
                        dict(
                            phase="selected_AOSS_sizes", done=len(done), total=len(rows)
                        )
                    ),
                    flush=True,
                )
    assets = {
        f["path"]: f["bytes"] for r in rows for f in done[r["sample_key"]]["files"]
    }
    require(len(assets) == len(rows) * 11, "duplicate source asset paths")
    (args.deployment_root / "aoss-all.list0").write_bytes(
        b"\0".join(p.encode() for p in sorted(assets)) + b"\0"
    )
    (args.deployment_root / "aoss-sizes.json").write_text(
        json.dumps(
            dict(
                files=len(assets),
                bytes=sum(assets.values()),
                records=len(rows),
                canonical_views=8 * len(rows),
                method="selected-path stat only; no pack/geometry reads or full-file hashes",
            ),
            indent=2,
        )
        + "\n"
    )
    print(
        json.dumps(
            dict(
                phase="AOSS_sizing_complete",
                files=len(assets),
                bytes=sum(assets.values()),
            )
        ),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    extract = sub.add_parser(
        "extract-e1-images", help="materialize only the selected 128 x 8 E1 views"
    )
    extract.add_argument("--repo-root", type=Path, default=REPO)
    extract.add_argument("--experiment", type=Path, default=EXPERIMENT)
    extract.add_argument("--output-dir", type=Path, default=DEPLOYMENT / "e1-images")
    build_parser = sub.add_parser(
        "build", help="generate exact NUL-delimited transfer manifests"
    )
    build_parser.add_argument("--repo-root", type=Path, default=REPO)
    build_parser.add_argument("--experiment", type=Path, default=EXPERIMENT)
    build_parser.add_argument("--model-root", type=Path, default=MODEL)
    build_parser.add_argument("--deployment-root", type=Path, default=DEPLOYMENT)
    build_parser.add_argument("--workspace-root", type=Path, default=WORKSPACE)
    build_parser.add_argument("--aoss-root", type=Path, default=Path("/mnt/aoss"))
    build_parser.add_argument(
        "--e1-images", type=Path, default=DEPLOYMENT / "e1-images"
    )
    views_parser = sub.add_parser(
        "list-canonical-views",
        help="expand copied selected manifests on the ACP transfer task",
    )
    views_parser.add_argument("--selection", type=Path, required=True)
    views_parser.add_argument("--workspace-root", type=Path, default=WORKSPACE)
    measure = sub.add_parser(
        "measure-assets", help="resume exact selected AOSS file size inventory"
    )
    measure.add_argument("--experiment", type=Path, default=EXPERIMENT)
    measure.add_argument("--deployment-root", type=Path, default=DEPLOYMENT)
    measure.add_argument("--aoss-root", type=Path, default=Path("/mnt/aoss"))
    measure.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.command == "extract-e1-images":
        extract_e1_images(args)
    elif args.command == "build":
        build(args)
    elif args.command == "measure-assets":
        measure_assets(args)
    else:
        list_canonical_views(args)


if __name__ == "__main__":
    main()
