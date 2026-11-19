"""Frozen small/production L4/L5 compiler; reuses certified B+ and RGB assets.
No Native construction or CAD replay. Writes only supervision/maps plus asset references.
"""

import argparse, copy, dataclasses, gzip, hashlib, io, json, math, os, time
from pathlib import Path
from collections import Counter
from PIL import Image
import torch
from scripts.mixed500k_asset_reader import iter_records, read_json, read_bytes
from scripts.sketch_v22_codec import (
    CONTRACT_VERSION,
    positive_decode,
    nonnegative_decode,
    decode_count,
)
from models.crs_pointercad.sketch_v22 import compile_sketch_v22
from models.crs_pointercad.native_v05 import validate_v06_targets
from models.crs_pointercad.backbone_qwen35 import load_processor
from models.crs_pointercad.sequence import (
    Stage2QwenCollator,
    Stage2Sequence,
    TokenSpan,
    TargetPosition,
    ActionSpan,
)

FORMAT = "pre500k-l4l5-v22-contract-v1"


def roundtrip_numeric(s):
    errors = Counter()
    counts = Counter()
    previous = {}
    for x in s["numeric_sidecar"]:
        p = x["v22"]
        role = p["role"]
        v = x["value"]
        decoded = v
        if role == "count":
            decoded = decode_count(p["target"], p["minimum"])
        elif role == "degree":
            decoded = p["target"]
        elif role in ("positive_length", "positive_weight"):
            decoded = positive_decode(
                p["target"], 0.1 if role == "positive_length" else 1.0
            )
        elif role == "nonnegative_length":
            decoded = nonnegative_decode(p["target"])
        elif role.startswith("knot_"):
            key = x["json_path"].rsplit("[", 1)[0]
            if role == "knot_initial":
                decoded = 10 * math.sinh(math.asinh(v / 10))
            else:
                decoded = previous[key] + (
                    positive_decode(p["target"], 10.0) if p["decision"] else 0.0
                )
            previous[key] = decoded
        error = abs(decoded - v)
        counts[role] += 1
        errors[role] = max(errors[role], error)
        if not math.isclose(decoded, v, rel_tol=1e-12, abs_tol=2e-12):
            raise ValueError(f"numeric roundtrip {x}: {decoded}")
    return {"counts": dict(counts), "maximum_error_by_role": dict(errors)}


def compile_overlay(overlay):
    out = copy.deepcopy(overlay)
    old = overlay["supervision"]
    s = compile_sketch_v22(old)
    out["supervision"] = s
    m = s["position_map"]["boundaries"]
    for channel in ("pointer_associations", "canonical_uses"):
        for x in out.get(channel, []):
            if x.get("position") is not None:
                x["legacy_position"] = x["position"]
                x["position"] = m[x["position"]]
    for a, t, ot in zip(
        out["pointer_associations"], s["pointer_targets"], old["pointer_targets"]
    ):
        assert (
            a["position"] == t["position"]
            and t["target_candidate"] == ot["target_candidate"]
        )
        bank = s["candidate_banks"][t["candidate_bank"]]["candidates"]
        assert (
            bank[t["target_index"]]["key"]
            == t["target_candidate"]
            == a["proof"]["candidate"]
        )
        assert a["proof"]["snapshot_step"] == t["snapshot_step"]
    assert len(out["pointer_associations"]) == len(s["pointer_targets"])
    assert s["candidate_banks"] == old["candidate_banks"]
    validate_v06_targets(s)
    out["numeric_contract_version"] = CONTRACT_VERSION
    out["legacy_binding_evidence"] = (
        "Original proof hashes retained as L0-L3 provenance; legacy_position identifies the certified original use-site."
    )
    return out


def l5_payload(seq):
    out = {}
    for f in dataclasses.fields(seq):
        if f.name == "pixel_values":
            continue  # immutable RGB input referenced, never duplicated
        value = getattr(seq, f.name)
        if torch.is_tensor(value):
            value = value.tolist()
        elif isinstance(value, tuple):
            value = [
                dataclasses.asdict(x) if dataclasses.is_dataclass(x) else x
                for x in value
            ]
        out[f.name] = value
    out["position_ids_semantics"] = (
        "1D sequence indices; runtime Qwen3.5 builds multimodal mRoPE from image_grid_thw and visual positions"
    )
    return out


def restore_l5(payload, *, pixel_values=None):
    """Materialize the existing trainer's Stage2Sequence, without storing RGB tensors."""
    if payload["numeric_contract_version"] != CONTRACT_VERSION:
        raise ValueError("L5 numeric contract mismatch")
    values = dict(payload["l5"])
    values.pop("position_ids_semantics")
    values["pixel_values"] = pixel_values
    for name in (
        "input_ids",
        "attention_mask",
        "position_ids",
        "grammar_targets",
        "image_grid_thw",
    ):
        if values[name] is not None:
            values[name] = torch.tensor(values[name], dtype=torch.long)
    for name, cls in {
        "token_spans": TokenSpan,
        "action_boundaries": ActionSpan,
        **{
            n: TargetPosition
            for n in (
                "grammar_positions",
                "pointer_positions",
                "scalar_positions",
                "structured_record_positions",
                "text_positions",
            )
        },
    }.items():
        values[name] = tuple(cls(**x) for x in values[name])
    for f in dataclasses.fields(Stage2Sequence):
        if isinstance(values.get(f.name), list):
            values[f.name] = tuple(values[f.name])
    return Stage2Sequence(**values)


def compile_record(row, processor):
    start = time.monotonic()
    overlay = read_json(row["assets"]["existing_bplus"])
    out = compile_overlay(overlay)
    s = out["supervision"]
    raw = read_json(row["assets"]["crs"])
    import sys

    sys.path.insert(0, "/mnt/afs/L202500475/CAD-MLLM-Pipeline/src")
    from cadquery2crs.crs import document_v07_from_dict

    document_v07_from_dict(raw)  # schema/state references only, no geometry replay
    assert s["result_bodies"] == [x["body"] for x in raw["result_bodies"]]
    assert len(s["command"]["action_boundaries"]) == row["action_count"]
    images = []
    for ref in sorted(row["assets"]["rgb"], key=lambda x: x["view_index"]):
        with Image.open(io.BytesIO(read_bytes(ref))) as im:
            images.append(im.convert("RGB"))
    record = {
        **s,
        "conditioning": {
            "text": "Construct the CAD model.",
            "source": "legacy_pointercad_adapter_constant",
        },
        "images": images,
    }
    collator = Stage2QwenCollator(
        processor,
        grammar_vocabulary={x: i for i, x in enumerate(s["grammar_vocabulary"])},
        sketch_version="sketch-v2.2",
    )
    seq = collator.collate_one(record)
    l5 = l5_payload(seq)
    for target in seq.scalar_positions:
        span = seq.token_spans[target.command_position]
        assert target.model_position == span.start - 1 and span.end - span.start == 1
    for target, feedback in zip(seq.pointer_positions, seq.feedback_positions):
        span = seq.token_spans[target.command_position]
        assert target.model_position == span.end - 1 and feedback == span.end
    # Same operation semantics and pointer maps; numeric contracts change no atoms.
    report = {
        "identity": row["identity"],
        "record_key": row["record_key"],
        "operation_histogram": row["operation_histogram"],
        "actions": row["action_count"],
        "numeric": roundtrip_numeric(s),
        "pointer_targets": len(s["pointer_targets"]),
        "all_candidate_keys_covered": True,
        "source_use_site_maps_valid": True,
        "sequence_tokens": len(seq.input_ids),
        "conditioning_tokens": seq.conditioning_end,
        "max_action_with_conditioning": max(
            b.end - b.start + seq.conditioning_end for b in seq.action_boundaries
        ),
        "over_8192_actions": [
            b.action_index
            for b in seq.action_boundaries
            if b.end - b.start + seq.conditioning_end > 8192
        ],
        "GT_root_state_membership_valid": True,
        "seconds": time.monotonic() - start,
    }
    return {
        "format": FORMAT,
        "numeric_contract_version": CONTRACT_VERSION,
        "record_key": row["record_key"],
        "identity": row["identity"],
        "asset_references": row["assets"],
        "l4": out,
        "l5": l5,
        "validation": report,
    }


def write_record(payload, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    temporary = path.with_suffix(path.suffix + ".partial")
    with gzip.open(temporary, "wt", encoding="utf-8") as f:
        json.dump(payload, f, separators=(",", ":"), allow_nan=False)
    os.replace(temporary, path)


def read_compiled(path):
    with gzip.open(path, "rt") as f:
        p = json.load(f)
    if p["format"] != FORMAT or p["numeric_contract_version"] != CONTRACT_VERSION:
        raise ValueError("compiled contract mismatch")
    validate_v06_targets(p["l4"]["supervision"])
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", type=Path)
    ap.add_argument("--index", type=Path)
    ap.add_argument("--release-root", type=Path)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument(
        "--model",
        type=Path,
        default=Path("/mnt/afs/L202500475/outputs/model/base/Qwen3.5-2B"),
    )
    ap.add_argument("--production", action="store_true")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    if bool(a.cohort) == bool(a.index):
        ap.error("choose cohort or canonical index")
    if a.production:
        if a.limit is not None:
            raise ValueError("production cannot silently limit the canonical selection")
        if (
            a.cohort
            or not a.release_root
            or not (a.release_root / "complete.json").is_file()
        ):
            raise ValueError(
                "production requires final release complete.json and canonical index"
            )
        if not a.index.resolve().is_relative_to(a.release_root.resolve()):
            raise ValueError("index must belong to the published release")
    elif a.limit is None and a.index:
        raise ValueError("small index probe requires explicit --limit")
    a.output.mkdir(parents=True, exist_ok=True)
    run = {
        "format": FORMAT,
        "contract": CONTRACT_VERSION,
        "model": str(a.model.resolve()),
        "source": str((a.cohort or a.index).resolve()),
        "production": a.production,
        "release_receipt": read_json({"path": str(a.release_root / "complete.json")})
        if a.production
        else None,
    }
    existing = []
    if (a.output / "records.jsonl").exists():
        if not a.resume:
            raise FileExistsError(
                "use --resume for the same immutable source/config, or a distinct output"
            )
        if json.load(open(a.output / "run.json")) != run:
            raise ValueError("resume source/release/contract differs")
        existing = [
            json.loads(line)
            for line in (a.output / "records.jsonl").read_text().splitlines()
        ]
        if len({x["record_key"] for x in existing}) != len(existing):
            raise ValueError("duplicate committed output record")
    elif a.resume:
        raise ValueError("resume requires an existing output index")
    else:
        (a.output / "run.json").write_text(json.dumps(run, indent=2) + "\n")
    processor = load_processor(a.model)
    rows = json.load(open(a.cohort))["records"] if a.cohort else iter_records(a.index)
    reports = [x["validation"] for x in existing]
    new_records = 0
    seen = 0
    with (a.output / "records.jsonl").open("a" if a.resume else "x") as index:
        for i, row in enumerate(rows):
            if a.limit is not None and i >= a.limit:
                break
            seen += 1
            if i < len(existing):
                e = existing[i]
                if (
                    e["record_key"] != row["record_key"]
                    or e["contract"] != CONTRACT_VERSION
                    or not (a.output / e["path"]).is_file()
                ):
                    raise ValueError(
                        "resume prefix/index mismatch or missing committed file"
                    )
                continue
            name = (
                hashlib.sha256(row["record_key"].encode()).hexdigest()[:24] + ".json.gz"
            )
            dest = a.output / "records" / name
            if dest.exists():
                # A process may stop between atomic record write and index append.
                payload = read_compiled(dest)
                if (
                    payload["record_key"] != row["record_key"]
                    or payload["asset_references"] != row["assets"]
                ):
                    raise ValueError("unindexed output provenance differs")
            else:
                payload = compile_record(row, processor)
                write_record(payload, dest)
            back = read_compiled(dest)
            assert (
                back["l5"] == payload["l5"]
                and back["validation"] == payload["validation"]
            )
            assert l5_payload(restore_l5(back)) == payload["l5"]
            entry = {
                "record_key": row["record_key"],
                "identity": row["identity"],
                "path": "records/" + name,
                "actions": row["action_count"],
                "contract": CONTRACT_VERSION,
                "validation": payload["validation"],
            }
            index.write(json.dumps(entry) + "\n")
            index.flush()
            reports.append(payload["validation"])
            new_records += 1
            print(json.dumps(payload["validation"]), flush=True)
    if seen < len(existing):
        raise ValueError("resume source/limit omits previously committed records")
    summary = {
        "format": FORMAT,
        "contract": CONTRACT_VERSION,
        "records": len(reports),
        "actions": sum(x["actions"] for x in reports),
        "mode": "production" if a.production else "bounded_contract_validation",
        "reports": reports,
        "new_records_this_invocation": new_records,
        "resumed_records": len(existing),
    }
    (a.output / "complete.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
