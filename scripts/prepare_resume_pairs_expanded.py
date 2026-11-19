"""Bounded Chamfer source audit; no writes to staging or data-session metadata."""

import json, collections, importlib.util, hashlib, shutil
from pathlib import Path

W = Path("/mnt/afs/L202500475/outputs/data/releases/mixed500k-v3")
O = Path(
    "/mnt/afs/L202500475/experiment/pre500k-final-validation-resume-20261103/cohort/paired-expanded"
)
O.mkdir(parents=True, exist_ok=True)
spec = importlib.util.spec_from_file_location("reader", W / "package/reader.py")
reader = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reader)
counts = collections.Counter()
candidates = []
prior = json.load(
    open(
        "/mnt/afs/L202500475/experiment/pre500k-final-validation-resume-20261103/cohort/paired/audit.json"
    )
)
seen = {tuple(x["identity"]) for x in prior}
for line in (W / "indexes/train_records.jsonl").open():
    r = json.loads(line)
    if (
        r["operation_histogram"].get("ChamferFeature")
        and counts[r["source"]] < 200
        and tuple(r["identity"]) not in seen
    ):
        candidates.append(r)
        counts[r["source"]] += 1
selection = []
audit = []
manifest = []
for r in candidates:
    try:
        c = reader.read_json(r["assets"]["crs"])
        features = [
            (k, v) for k, v in c["features"].items() if v["type"] == "ChamferFeature"
        ]
        entry = dict(identity=r["identity"], crs=r["assets"]["crs"], features=features)
        audit.append(entry)
        print(
            json.dumps(
                dict(
                    identity=r["identity"],
                    chamfer_types=[f.get("chamfer_type") for _, f in features],
                )
            ),
            flush=True,
        )
        if not any(
            "TwoDistances" in json.dumps(f) or "edge_sides" in json.dumps(f)
            for _, f in features
        ):
            continue
        o = reader.read_json(r["assets"]["existing_bplus"])
        s = o["supervision"]
        actions = []
        for b in s["command"]["action_boundaries"]:
            ps = [
                p
                for p in s["pointer_targets"]
                if p["action_index"] == b["action_index"]
            ]
            if s["command"]["tokens"][b["start"]] == "<sc>" and {"EDGE", "FACE"} <= {
                p["kind"] for p in ps
            }:
                actions.append(b["action_index"])
        entry["paired_actions"] = actions
        if not actions:
            continue
        dest = O / "records" / hashlib.sha256(r["record_key"].encode()).hexdigest()[:16]
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "overlay.json").write_text(json.dumps(o))
        (dest / "original-v3-record.json").write_text(json.dumps(r, indent=2))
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
                dict(
                    format="stage2-eight-view-images-v1",
                    entries=[dict(corpus_identity=r["identity"], views=views)],
                )
            )
        )
        native = json.loads((dest / "native/record.json").read_text())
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
        )
        selection.append(row)
        manifest.extend(
            dict(identity=r["identity"], action=x, bucket="paired") for x in actions[:1]
        )
    except Exception as e:
        audit.append(dict(identity=r["identity"], error=repr(e)))
        print(repr(e), flush=True)
    (O / "audit.json").write_text(json.dumps(audit, indent=2))
    if len(selection) >= 6:
        break
(O / "audit.json").write_text(json.dumps(audit, indent=2))
base = json.load(
    open(
        "/mnt/afs/L202500475/experiment/pre500k-final-validation-20261102/cohort/selection.json"
    )
)
base.update(
    records=selection,
    development_records=[],
    overlay_root=str(O),
    _overlay_root=str(O),
    _index_path=str(O / "selection.json"),
)
(O / "selection.json").write_text(json.dumps(base, indent=2))
(O / "manifest.json").write_text(json.dumps(dict(paired=manifest), indent=2))
print("DONE", len(selection))
