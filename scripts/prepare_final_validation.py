"""Read existing v3 metadata and a bounded real CRS cohort; no production writes."""

import collections, hashlib, importlib.util, json, shutil
from pathlib import Path

W = Path("/mnt/afs/L202500475/outputs/data/releases/mixed500k-v3")
O = Path("/mnt/afs/L202500475/experiment/pre500k-final-validation-20261102/cohort")
spec = importlib.util.spec_from_file_location("reader", W / "package/reader.py")
reader = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reader)


def walk(x, path=""):
    if isinstance(x, dict):
        yield path, x
        for k, v in x.items():
            yield from walk(v, path + "." + k)
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from walk(v, path + f"[{i}]")


def main():
    cov = {}
    for source in ["zero2cad", "cadquarry", "cadevolve"]:
        with (W / f"metadata/coverage-{source}.jsonl").open() as f:
            for line in f:
                r = json.loads(line)
                if r.get("curve_counts", {}).get("NURBS") or r.get(
                    "edge_face_pair_items"
                ):
                    cov[r["record_key"]] = r
    selected = []
    counts = collections.Counter()
    with (W / "indexes/train_records.jsonl").open() as f:
        for line in f:
            r = json.loads(line)
            c = cov.get(r["record_key"], {})
            n = bool(c.get("curve_counts", {}).get("NURBS"))
            paired = bool(c.get("edge_face_pair_items"))
            label = "paired" if paired else "nurbs" if n else None
            if label and counts[(r["source"], label)] < 12:
                selected.append((r, label))
                counts[(r["source"], label)] += 1
    survey = []
    candidates = []
    pairs = []
    for r, label in selected:
        try:
            crs = reader.read_json(r["assets"]["crs"])
            curves = []
            for path, x in walk(crs):
                if "nurb" in str(x.get("type", "")).lower():
                    k = x.get("knots", [])
                    w = x.get("weights", [])
                    curves.append(
                        dict(
                            path=path,
                            degree=x.get("degree"),
                            control_points=len(x.get("control_points", [])),
                            knots=k,
                            weights=w,
                            periodic=x.get("is_periodic"),
                            domain=[min(k), max(k)] if k else None,
                            nonunit_weights=any(v != 1 for v in w),
                        )
                    )
            o = reader.read_json(r["assets"]["existing_bplus"])
            s = o["supervision"]
            actions = []
            for b in s["command"]["action_boundaries"]:
                ps = [
                    p
                    for p in s["pointer_targets"]
                    if p["action_index"] == b["action_index"]
                ]
                if s["command"]["tokens"][b["start"]] == "<sc>" and {
                    "EDGE",
                    "FACE",
                } <= {p["kind"] for p in ps}:
                    actions.append(b["action_index"])
            entry = dict(
                identity=r["identity"],
                source=r["source"],
                record_key=r["record_key"],
                curves=curves,
                paired_actions=actions,
                original_membership="v3 train; diagnostic heldout withheld from updates",
            )
            survey.append(entry)
            if curves:
                candidates.append((r, o, entry))
            if actions:
                pairs.append((r, o, entry))
        except Exception as e:
            survey.append(dict(identity=r["identity"], error=repr(e)))
        (O / "v3-survey.json").write_text(json.dumps(survey, indent=2))
        print(json.dumps(survey[-1]), flush=True)
    # Bounded, source-balanced records. Favor smaller complex curves for learning feasibility.
    chosen = []
    for source in ["zero2cad", "cadquarry", "cadevolve"]:
        rows = sorted(
            [x for x in candidates if x[0]["source"] == source],
            key=lambda x: sum(len(c["knots"]) for c in x[2]["curves"]),
        )[:4]
        chosen.extend(
            (r, o, e, "train" if i < 2 else "heldout")
            for i, (r, o, e) in enumerate(rows)
        )
    chosen.extend((r, o, e, "paired") for r, o, e in pairs[:4])
    rows = []
    membership = collections.defaultdict(list)
    for r, o, e, split in chosen:
        name = hashlib.sha256(r["record_key"].encode()).hexdigest()[:16]
        dest = O / "records" / name
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "overlay.json").write_text(json.dumps(o))
        refs = {
            "native/" + k: v
            for k, v in r["assets"]["native_v2"].items()
            if k in ["record.json", "record.pack"]
        }
        refs.update(
            {f"images/view_{x['view_index']:02d}.png": x for x in r["assets"]["rgb"]}
        )
        refs["crs.json"] = r["assets"]["crs"]
        for path, ref in refs.items():
            dst = dest / path
            dst.parent.mkdir(exist_ok=True)
            if dst.exists():
                continue
            if "path" in ref and not path.startswith("images/"):
                dst.symlink_to(ref["path"])
            else:
                with reader.AssetReader(ref) as src, dst.open("wb") as out:
                    shutil.copyfileobj(src, out, 1024 * 1024)
        from PIL import Image

        views = []
        for i in range(8):
            with Image.open(dest / f"images/view_{i:02d}.png") as im:
                w, h = im.size
            views.append(
                dict(
                    view_index=i,
                    source="canonical_render",
                    renderer_version="reused-certified-canonical",
                    width=w,
                    height=h,
                    locator=f"images/view_{i:02d}.png",
                )
            )
        (dest / "images.json").write_text(
            json.dumps(
                {
                    "format": "stage2-eight-view-images-v1",
                    "entries": [dict(corpus_identity=r["identity"], views=views)],
                }
            )
        )
        native = json.loads((dest / "native/record.json").read_text())
        s = o["supervision"]
        row = dict(
            identity=r["identity"],
            overlay=str(dest / "overlay.json"),
            native_record=str(dest / "native/record.json"),
            image_manifest=str(dest / "images.json"),
            image_source="canonical_render",
            actions=len(s["command"]["action_boundaries"]),
            pointers=len(s["pointer_targets"]),
            execution_id=s["execution"]["execution_id"],
            crs_sha256=o["source_crs_sha256"],
            record_pack_sha256=native["record_pack_sha256"],
            crs=str(dest / "crs.json"),
            source=r["source"],
            group_key=r["group_key"],
        )
        rows.append(row)
        membership[split].append(dict(**e, selection=row))
        (dest / "original-v3-record.json").write_text(json.dumps(r, indent=2))
    selection = dict(
        schema="pointer-v06-b4-train2k-selection-v1",
        representation="pointer/0.3",
        supervision="0.6-causal-generative",
        grammar_vocabulary_sha256=s["grammar_vocabulary_sha256"],
        overlay_root=str(O),
        _overlay_root=str(O),
        _index_path=str(O / "selection.json"),
        selection_purpose="smoke",
        records=rows,
        development_records=[],
        validation_records=[],
        test_records=[],
    )
    (O / "selection.json").write_text(json.dumps(selection, indent=2))
    (O / "manifest.json").write_text(json.dumps(membership, indent=2))
    print("DONE", {k: len(v) for k, v in membership.items()}, flush=True)


if __name__ == "__main__":
    main()
