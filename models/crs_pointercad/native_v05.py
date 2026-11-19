"""Certified Pointer v0.5 release consumer. No OCC resolution or replay."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
from typing import Any, Mapping

from .brep_bridge import PackedV2Record, FrozenCandidateKey
from .heads import RECORD_DIMS_V05
from .images import Zero2CADArrowImageProvider
from .contracts import PointerType

V05 = "0.5-causal-targets"
V06 = "0.6-causal-generative"
V06_GRAMMAR_SHA256 = "d51ff734758b4a0d563ec30456d4c42d4efe82018b79cd59473b15b96ffc79ec"
V06_POINTER_MARKERS = {
    "BODY": "<body_ptr>",
    "FACE": "<face_ptr>",
    "EDGE": "<edge_ptr>",
    "PROFILE": "<profile_ptr>",
    "SKETCH_REFERENCE": "<sketch_reference_ptr>",
    "RESOLVED_GEOMETRY": "<resolved_geometry_ptr>",
}
CHANNELS = (
    "grammar_targets",
    "pointer_targets",
    "parameter_targets",
    "geometry_scalar_targets",
    "record_targets",
    "declaration_targets",
    "text_targets",
    "deterministic_targets",
    "derived_targets",
)
UNITS = {
    "LENGTH": "metre",
    "ANGLE": "radian",
    "SCALAR": "dimensionless",
    "INTEGER": "integer",
}


def canonical_digest(value):
    return hashlib.sha256(
        json.dumps(
            value,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        ).encode()
    ).hexdigest()


def file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def supervision_dispatch(record):
    """Reject mixed versions; absent legacy tags retain the existing fixture API."""
    version = record.get("supervision_version", "0.4-causal-targets")
    profile = record.get("profile", {"name": "pointer", "version": "0.1"})
    expected = {"0.4-causal-targets": "0.1", V05: "0.2", V06: "0.3"}
    require(
        version in expected
        and profile == {"name": "pointer", "version": expected.get(version)},
        "unsupported representation/supervision combination",
    )
    return version


def _validate_certified_targets(record, expected_version):
    """Check consumer ownership against B1 descriptors, never token searches.

    Full semantic/grammar validation remains B3's responsibility. This check
    makes dropping a consumer channel or introducing a second loss an error.
    """
    require(
        supervision_dispatch(record) == expected_version
        and record.get("ownership_version") == "numeric-ownership-v1",
        "unsupported certified numeric ownership contract",
    )
    require(
        all(isinstance(record.get(k), list) for k in CHANNELS),
        "missing certified target channel",
    )
    command = record["command"]
    atoms, descriptors = command["tokens"], command["emission_descriptors"]
    require(
        [d["position"] for d in descriptors] == list(range(len(atoms))),
        "missing ordered emission descriptors",
    )
    n = len(command["action_boundaries"])
    require(
        command["operations"] and len(command["operations"]) == n,
        "missing action operations",
    )
    grammar, numeric, text, deterministic, pointer = {}, {}, {}, {}, {}

    def located(target, category):
        pos = target["position"]
        require(
            type(pos) is int and 0 <= pos < len(atoms), "invalid target atom position"
        )
        d = descriptors[pos]
        require(
            d["category"] == category
            and target["action_index"] == d["action_index"]
            and target["field"] == d["field"]
            and target["json_path"] == d["json_path"],
            "target position/field/provenance differs from emission",
        )
        span = target["span"]
        require(
            type(span["start"]) is int
            and type(span["end"]) is int
            and 0 <= span["start"] <= pos < span["end"] <= len(atoms),
            "invalid target span",
        )
        return pos, d

    for target in record["grammar_targets"]:
        pos, d = located(target, descriptors[target["position"]]["category"])
        require(
            d["category"] in {"grammar", "pointer"}
            and pos not in grammar
            and atoms[pos] == target["label"]
            and record["grammar_vocabulary"][target["label_index"]] == target["label"],
            "invalid finite grammar label",
        )
        grammar[pos] = target
    for target in record["pointer_targets"]:
        pos, _ = located(target, "pointer")
        require(
            pos not in pointer and target["kind"] == target["target_candidate"]["kind"],
            "duplicate/wrong pointer kind",
        )
        require(
            "PTR_" + target["kind"] in {p.value for p in PointerType},
            f"certified consumer has no prediction head for {target['kind']}",
        )
        pointer[pos] = target

    def component(target, owner):
        pos, d = located(target, "numeric")
        value = target["value"]
        require(pos not in numeric, "duplicate numeric ownership")
        require(
            type(value) in (int, float)
            and math.isfinite(value)
            and float(atoms[pos]) == value
            and target["kind"] == d["numeric_kind"]
            and target["unit"] == UNITS[target["kind"]]
            and target["marker_position"] == d["marker_position"]
            and target.get("record_id") == d["record_id"]
            and target.get("component") == d["component"],
            "numeric value/type/unit/component/marker differs",
        )
        numeric[pos] = owner

    for channel in ("parameter_targets", "geometry_scalar_targets"):
        for target in record[channel]:
            component(target, channel)
    record_ids = {}
    layouts = {r["record_id"]: r for r in command["record_layouts"]}
    for target in record["record_targets"]:
        rid = target["record_id"]
        require(
            rid not in record_ids and rid in layouts,
            "duplicate/missing record descriptor",
        )
        layout = layouts[rid]
        require(
            all(
                target[k] == layout[k]
                for k in (
                    "position",
                    "action_index",
                    "field",
                    "json_path",
                    "record_type",
                    "derivation_version",
                )
            )
            and target["coordinate_context"]
            == descriptors[target["position"]]["coordinate_context"],
            "record layout/type/frame/provenance differs",
        )
        record_ids[rid] = target
        owner = target["numeric_owner"]
        if owner == "record":
            require(
                target["record_type"] in RECORD_DIMS_V05
                and len(target["components"]) == RECORD_DIMS_V05[target["record_type"]]
                and not target["geometry_scalar_positions"],
                "unsupported/wrong record dimensions",
            )
            for c in target["components"]:
                require(c["record_id"] == rid, "record component owner differs")
                component(c, "record_targets")
            require(
                [[c["component"], c["position"]] for c in target["components"]]
                == layout["components"],
                "record component order differs",
            )
        else:
            require(
                owner == "geometry_scalars" and not target["components"],
                "unknown/duplicated record ownership",
            )
            expected = [
                t["position"]
                for t in record["geometry_scalar_targets"]
                if t["record_id"] == rid
            ]
            require(
                target["geometry_scalar_positions"] == expected,
                "record association lacks scalar owners",
            )
    for target in record["text_targets"]:
        pos, _ = located(target, "text")
        require(
            pos not in text
            and isinstance(target["value"], str)
            and json.loads(atoms[pos]) == target["value"],
            "invalid variable TEXT target",
        )
        text[pos] = target
    for target in record["deterministic_targets"]:
        pos, _ = located(target, "deterministic_id")
        require(
            target["prediction"] is False
            and target["value"] == atoms[pos]
            and pos not in deterministic,
            "deterministic identifiers cannot own prediction losses",
        )
        deterministic[pos] = target
    expected = {
        kind: {d["position"] for d in descriptors if d["category"] == kind}
        for kind in ("numeric", "pointer", "text", "deterministic_id")
    }
    require(
        set(grammar)
        == {
            d["position"]
            for d in descriptors
            if d["category"] in {"grammar", "pointer"}
        }
        and set(numeric) == expected["numeric"]
        and set(pointer) == expected["pointer"]
        and set(text) == expected["text"]
        and set(deterministic) == expected["deterministic_id"],
        "incomplete emitted-field supervision ownership",
    )
    require(set(record_ids) == set(layouts), "missing record association channel")
    require(
        len(record["declaration_targets"]) == len(command["declaration_layouts"]),
        "missing declaration supervision",
    )
    for declaration, layout in zip(
        record["declaration_targets"], command["declaration_layouts"]
    ):
        require(
            declaration["numeric_ownership"] == "association_only"
            and all(
                declaration[k] == layout[k]
                for k in (
                    "position",
                    "id_position",
                    "reference_id",
                    "role_count_position",
                    "role_positions",
                    "source_label_positions",
                    "source_pointer_position",
                    "direction_record_id",
                    "mode_position",
                    "text_position",
                )
            )
            and declaration["geometry_record_ids"] == layout["geometry_records"],
            "declaration association differs",
        )
        require(
            all(rid in record_ids for rid in declaration["geometry_record_ids"]),
            "declaration has missing geometry owner",
        )
        if declaration["direction_record_id"] is not None:
            require(
                declaration["direction_record_id"] in record_ids,
                "declaration direction owner missing",
            )
        require(
            declaration["source_pointer_position"] is None
            or declaration["source_pointer_position"] in pointer,
            "declaration source pointer owner missing",
        )
        require(
            declaration["text_position"] is None
            or declaration["text_position"] in text,
            "declaration TEXT owner missing",
        )
    require(
        all(t["prediction"] is False for t in record["derived_targets"]),
        "derived fields cannot own prediction losses",
    )
    return {
        **{k: len(record[k]) for k in CHANNELS},
        "record_owners": sum(
            t["numeric_owner"] == "record" for t in record["record_targets"]
        ),
        "record_components": sum(
            len(t["components"]) for t in record["record_targets"]
        ),
        "numeric_components": len(numeric),
    }


def validate_v05_targets(record):
    return _validate_certified_targets(record, V05)


def validate_v06_targets(record):
    counts = _validate_certified_targets(record, V06)
    vocabulary = record["grammar_vocabulary"]
    require(
        len(vocabulary) == 121
        and len(set(vocabulary)) == 121
        and record.get("grammar_vocabulary_sha256") == V06_GRAMMAR_SHA256
        and canonical_digest(vocabulary) == V06_GRAMMAR_SHA256,
        "pointer/0.3 grammar inventory differs from canonical B3",
    )
    require(
        "<pe>" not in vocabulary
        and "VERTEX" not in vocabulary
        and set(V06_POINTER_MARKERS.values()) <= set(vocabulary)
        and {"<result_bodies>", "<results_end>", "<es>", "<em>"} <= set(vocabulary),
        "pointer/0.3 vocabulary lacks causal markers",
    )
    command = record["command"]
    atoms, boundaries = command["tokens"], command["action_boundaries"]
    require(
        bool(boundaries)
        and atoms[-1] == "<em>"
        and atoms.count("<em>") == 1
        and len(atoms) == boundaries[-1]["end"] + 1,
        "v0.6 program termination differs",
    )
    require(
        all(
            b["action_index"] == i
            and b["start"] < b["end"]
            and atoms[b["end"] - 1] == "<es>"
            and (i == 0 or b["start"] == boundaries[i - 1]["end"])
            for i, b in enumerate(boundaries)
        ),
        "v0.6 action boundaries differ",
    )
    require(
        all(
            atoms[t["position"]] == V06_POINTER_MARKERS[t["kind"]]
            for t in record["pointer_targets"]
        ),
        "pointer target kind differs from generated marker",
    )
    terminal = [t for t in record["grammar_targets"] if t["label"] == "<em>"]
    require(
        len(terminal) == 1
        and terminal[0]["position"] == len(atoms) - 1
        and terminal[0]["action_index"] == len(boundaries),
        "program stop lacks final-action grammar target",
    )
    roots = record.get("result_bodies")
    require(
        isinstance(roots, list)
        and bool(roots)
        and len(set(roots)) == len(roots)
        and all(
            isinstance(body, str) and re.fullmatch(r"body_[0-9]{6}", body)
            for body in roots
        ),
        "v0.6 final Body roots are missing or malformed",
    )
    root_targets = [
        t for t in record["parameter_targets"] if t["role"] == "ResultBodyOrdinal"
    ]
    require(
        len(root_targets) == len(roots)
        and [t["value"] for t in root_targets] == [int(body[5:]) for body in roots]
        and all(
            t["kind"] == "INTEGER"
            and t["unit"] == "integer"
            and t["action_index"] == len(boundaries) - 1
            and atoms[t["marker_position"]] == "<iv>"
            for t in root_targets
        ),
        "final Body ordinals lack final-action integer targets",
    )
    final = boundaries[-1]
    require(
        atoms[final["start"] : final["end"]].count("<result_bodies>") == 1
        and atoms[final["start"] : final["end"]].count("<results_end>") == 1
        and atoms[: final["start"]].count("<result_bodies>") == 0
        and atoms[: final["start"]].count("<results_end>") == 0
        and atoms[final["end"] - 2] == "<results_end>",
        "v0.6 final-root trailer differs",
    )
    return counts


def verify_pointer_state(target, association, state, pack):
    """Check a target against the exact pack snapshot and its payload/registry."""
    proof = association["proof"]
    provenance = state.certified_provenance
    kind, step = target["kind"], state.action_index
    require(
        state.certified_snapshot is not None
        and target["execution_id"]
        == proof["execution_id"]
        == state.certified_execution_id
        == provenance["execution_id"]
        and target["snapshot_step"]
        == target["execution_action_index"]
        == proof["snapshot_step"]
        == step
        and target["action_index"] + provenance["action_offset"] == step,
        "mixed execution or stale causal snapshot",
    )
    require(
        proof["record_pack_sha256"] == provenance["record_pack_sha256"]
        and proof["kind"] == kind,
        "pointer pack/kind provenance differs",
    )
    state_data, view = provenance["state"], provenance["view"]
    rows = state_data["candidates"][kind]
    index = target["target_index"]
    require(
        type(index) is int
        and 0 <= index < len(rows)
        and proof["bank_index"] == index
        and rows[index]["key"] == target["target_candidate"] == proof["candidate"],
        "wrong bank index or CandidateKey",
    )
    require(
        proof["ordered_bank_sha256"] == canonical_digest([row["key"] for row in rows])
        and proof["candidate_row_sha256"] == canonical_digest(rows[index])
        and proof["state_sha256"] == provenance["state_sha256"]
        and proof["view_sha256"] == provenance["view_sha256"],
        "wrong ordered bank, row, state or view identity",
    )
    require(
        (
            association["position"],
            association["action_index"],
            association["json_path"],
            association["representative"],
        )
        == (
            target["position"],
            target["action_index"],
            target["json_path"],
            target["canonical_target"],
        ),
        "use-site association differs",
    )
    native = proof["native"]
    owner = target["target_candidate"]["owner"]
    if native is not None:
        require(
            any(
                row["owner"] == owner and row["block"] == native["block"]
                for row in view["owners"]
            ),
            "Native payload is absent from causal view",
        )
        block = native["block"]
        require(
            hashlib.sha256(pack.archive.read(f"payloads/{block}.json")).hexdigest()
            == native["metadata_sha256"]
            and hashlib.sha256(pack.archive.read(f"payloads/{block}.npz")).hexdigest()
            == native["arrays_sha256"],
            "Native payload association changed",
        )
        if kind in {"FACE", "EDGE"}:
            meta = pack._json(f"payloads/{block}.json")
            names = ("face_features", "edge_features", "loose_edge_features")
            require(native["array_name"] in names, "missing topology payload array")
            keys = meta["keys"][names.index(native["array_name"])]
            require(
                type(native["row_index"]) is int
                and 0 <= native["row_index"] < len(keys)
                and keys[native["row_index"]] == target["target_candidate"],
                "Native row/key association differs",
            )
    else:
        registry = proof["registry"]
        require(
            registry in {"profiles", "sketch_references", "references"}
            and owner in state_data[registry],
            "missing saved construction registry evidence",
        )
    return FrozenCandidateKey.from_dict(target["target_candidate"])


@dataclass(frozen=True)
class CertifiedRecordV05:
    identity: tuple[str, str, str, str]
    supervision: Mapping[str, Any]
    overlay: Mapping[str, Any]
    native_root: Path
    entry: Mapping[str, Any]


class CertifiedPointerV05Corpus:
    """Explicit certified release loading; one bounded Native pack cache."""

    def __init__(
        self,
        release,
        *,
        corpus_root,
        anchors,
        b3_source,
        verifier_python,
        verification_output,
        image_index=None,
        arrow_root=None,
        image_certification=None,
        accepted_b3_commit="88bc60c134c30ae131bb8bcf1be9c17f8d7c3e27",
        verified_receipt=None,
        verified_receipt_sha256=None,
        reuse_verified_receipt_without_rehash=False,
        write_verification_copy=True,
        use_published_overlay=False,
    ):
        self.root = Path(release).resolve()
        self.manifest = json.loads((self.root / "manifest.json").read_text())
        require(
            (
                self.manifest["schema"],
                self.manifest["representation"],
                self.manifest["supervision"],
            )
            == ("native-v2-pointer-v05-release-v1", "pointer/0.2", V05),
            "incompatible certified release",
        )
        output = Path(verification_output).resolve()
        if write_verification_copy:
            output.parent.mkdir(parents=True, exist_ok=True)
        if use_published_overlay:
            # The accepted B3 publisher already verified every A-line anchor,
            # compiled overlay and release before writing this manifest. Read
            # only the small admission metadata needed by this consumer.
            require(
                self.manifest["compiler"]["source_commit"] == accepted_b3_commit,
                "published B3 compiler differs",
            )
            trusted = json.loads(Path(anchors).read_text())
            require(
                trusted.get("schema") == "native-v2-b3-pinned-evidence-v1"
                and len(trusted["certified"]) == len(self.manifest["entries"]),
                "published B3 anchor inventory differs",
            )
            anchors_by_id = {
                row["anchor"]["record_id"]: row for row in trusted["certified"]
            }
            require(
                len(anchors_by_id) == len(self.manifest["entries"]),
                "duplicate published B3 anchors",
            )
            admission_rows = []
            for entry in self.manifest["entries"]:
                anchor = anchors_by_id[entry["record_id"]]
                relative = Path(anchor["record_path"])
                require(
                    not relative.is_absolute() and ".." not in relative.parts,
                    "published Native record path escapes corpus",
                )
                root = (Path(corpus_root) / relative).resolve()
                record = json.loads((root / "record.json").read_text())
                require(
                    record["admission"]["status"] == "PASS"
                    and record["identity"]
                    == entry["identity"]
                    == anchor["anchor"]["identity"]
                    and record["record_pack_sha256"]
                    == entry["record_pack_sha256"]
                    == dict(anchor["anchor"]["files"])["record.pack"]
                    and (root / "record.pack").is_file(),
                    "published B3/Native admission identity differs",
                )
                admission_rows.append(
                    {
                        "record_id": entry["record_id"],
                        "root": str(root),
                        "identity": entry["identity"],
                        "execution_id": entry["execution_id"],
                        "conditioning": record["conditioning"],
                    }
                )
            receipt = {"records": admission_rows}
        elif verified_receipt is None:
            script = (
                Path(__file__).resolve().parents[2]
                / "scripts/check_pointer_v05_release.py"
            )
            argv = [
                str(verifier_python),
                str(script),
                "--b3-source",
                str(b3_source),
                "--corpus-root",
                str(corpus_root),
                "--anchors",
                str(anchors),
                "--release",
                str(self.root),
                "--output",
                str(output),
                "--expected-b3-commit",
                accepted_b3_commit,
            ]
            with output.with_suffix(".log").open("w") as log:
                subprocess.run(argv, stdout=log, stderr=subprocess.STDOUT, check=True)
            receipt = json.loads(output.read_text())
        else:
            require(
                verified_receipt_sha256 is not None
                and file_sha(verified_receipt) == verified_receipt_sha256,
                "previous certified verification receipt hash differs",
            )
            receipt = json.loads(Path(verified_receipt).read_text())
            require(
                receipt.get("schema") == "pointer-v05-consumer-verification-v1"
                and receipt.get("b3_commit") == accepted_b3_commit
                and self.manifest["compiler"]["source_commit"] == accepted_b3_commit,
                "previous verification has different B3 provenance",
            )
            for name, checksum in self.manifest["compiler"]["source_files"]:
                require(
                    file_sha(Path(b3_source) / "src/cadquery2crs" / name) == checksum,
                    "B3 verifier source differs from certified release",
                )
            trusted = json.loads(Path(anchors).read_text())
            require(
                trusted.get("schema") == "native-v2-b3-pinned-evidence-v1"
                and len(trusted["certified"]) == len(self.manifest["entries"]),
                "trusted anchor membership differs from prior verification",
            )
            anchors_by_id = {
                row["anchor"]["record_id"]: row for row in trusted["certified"]
            }
            roots = {row["record_id"]: row for row in receipt["records"]}
            require(
                len(anchors_by_id) == len(roots) == len(self.manifest["entries"])
                and set(anchors_by_id)
                == set(roots)
                == {e["record_id"] for e in self.manifest["entries"]},
                "prior verification receipt has missing or duplicate records",
            )
            for entry in self.manifest["entries"]:
                anchor = anchors_by_id[entry["record_id"]]
                relative = Path(anchor["record_path"])
                require(
                    not relative.is_absolute() and ".." not in relative.parts,
                    "trusted Native record path escapes corpus",
                )
                root = (Path(corpus_root) / relative).resolve()
                record = roots[entry["record_id"]]
                require(
                    record["root"] == str(root)
                    and record["identity"] == entry["identity"]
                    and record["execution_id"] == entry["execution_id"]
                    and anchor["anchor"]["identity"] == entry["identity"],
                    "prior verification record identity or execution differs",
                )
                files = dict(anchor["anchor"]["files"])
                require(
                    set(files)
                    == {
                        "record.json",
                        "record.pack",
                        "execution_bindings.json",
                        "geometry_certificate.json",
                        "current-execution.step",
                    }
                    and files["record.pack"] == entry["record_pack_sha256"],
                    "trusted admission file inventory differs",
                )
                for name, checksum in files.items():
                    artifact = root / name
                    require(
                        artifact.is_file() and artifact.stat().st_size > 0,
                        f"trusted admission artifact missing: {entry['record_id']}/{name}",
                    )
                    if not reuse_verified_receipt_without_rehash:
                        require(
                            file_sha(artifact) == checksum,
                            f"trusted admission artifact changed: {entry['record_id']}/{name}",
                        )
            if write_verification_copy:
                output.write_bytes(Path(verified_receipt).read_bytes())
                output.with_suffix(".log").write_text(
                    "Reused hash-pinned B4 verification receipt; checked B3 sources and anchored paths. "
                    + (
                        "Deferred Native file hashes to per-record access.\n"
                        if reuse_verified_receipt_without_rehash
                        else "Rechecked all five anchored files per record.\n"
                    )
                )
        if not use_published_overlay:
            require(
                receipt["release_sha256"] == file_sha(self.root / "manifest.json")
                and receipt["anchors_sha256"] == file_sha(anchors),
                "verification receipt identity changed",
            )
        roots = {r["record_id"]: r for r in receipt["records"]}
        self.records = {}
        self.counts = Counter()
        for entry in self.manifest["entries"]:
            payload = (self.root / entry["artifact"]).read_bytes()
            if use_published_overlay:
                require(
                    len(payload) == entry["bytes"],
                    "published B3 overlay length differs",
                )
            else:
                require(
                    hashlib.sha256(payload).hexdigest() == entry["sha256"],
                    "overlay changed after B3 verification",
                )
            overlay = json.loads(payload)
            if use_published_overlay:
                require(
                    overlay["evidence"]["anchor"]
                    == anchors_by_id[entry["record_id"]]["anchor"]
                    and overlay["evidence"]["execution_id"] == entry["execution_id"],
                    "published B3 overlay anchor or execution differs",
                )
                supervision = overlay["supervision"]
                for target in supervision["pointer_targets"]:
                    bank = supervision["candidate_banks"][target["candidate_bank"]][
                        "candidates"
                    ]
                    require(
                        0 <= target["target_index"] < len(bank)
                        and bank[target["target_index"]]["key"]
                        == target["target_candidate"],
                        "published B3 Pointer target escapes its bank",
                    )
            else:
                self.counts.update(validate_v05_targets(overlay["supervision"]))
            row = roots[entry["record_id"]]
            require(
                row["identity"] == entry["identity"]
                and row["execution_id"] == entry["execution_id"],
                "verified record identity differs",
            )
            conditioning = row["conditioning"]
            require(
                conditioning["sha256"]
                == hashlib.sha256(conditioning["text"].encode()).hexdigest(),
                "invalid conditioning provenance",
            )
            supervision = {
                **overlay["supervision"],
                "conditioning": {k: conditioning[k] for k in ("text", "source")},
            }
            identity = tuple(entry["identity"])
            self.records[identity] = CertifiedRecordV05(
                identity, supervision, overlay, Path(row["root"]), entry
            )
        self.images = None
        if image_index is not None:
            require(
                arrow_root is not None and image_certification is not None,
                "images need certified index and actual Arrow root",
            )
            certificate = json.loads(Path(image_certification).read_text())
            require(
                certificate["format"] == "stage2-arrow-image-mapping-certification-v1"
                and certificate["index_sha256"] == file_sha(image_index),
                "image-index certification differs",
            )
            for record in self.records.values():
                sources = {
                    s["role"]: s for s in record.overlay["evidence"]["source_artifacts"]
                }
                require(
                    certificate["frozen_manifest_sha256"]
                    == sources["frozen_manifest"]["sha256"],
                    "image-to-CRS manifest identity differs",
                )
            self.images = Zero2CADArrowImageProvider(image_index, arrow_root)
        self._pack = None
        self._pack_identity = None
        self._use_published_overlay = use_published_overlay

    def __len__(self):
        return len(self.records)

    def collate_record(self, identity, collator):
        record = self.records[tuple(identity)]
        data = record.supervision
        if collator.stage2_conditioning == "multiview_vlm":
            require(
                self.images is not None,
                "certified CAD record has no verified image source",
            )
            data = {**data, "images": self.images.images_for(identity)}
        return collator(data)

    def state_for(self, identity, action_index):
        record = self.records[tuple(identity)]
        source = next(
            s
            for s in record.overlay["evidence"]["source_artifacts"]
            if s["role"] == "crs"
        )
        if not self._use_published_overlay:
            require(
                file_sha(source["path"]) == source["sha256"],
                "source CRS changed after certified admission",
            )
        if self._pack_identity != record.identity:
            self.close()
            pack_path = record.native_root / "record.pack"
            self._pack = PackedV2Record(
                pack_path,
                record.entry["record_pack_sha256"],
                verified_stat=PackedV2Record.fingerprint(pack_path)
                if self._use_published_overlay
                else None,
            )
            self._pack_identity = record.identity
        step = action_index + record.supervision["execution"]["action_offset"]
        state, brep = self._pack.state_for(
            step, certified_execution_id=record.entry["execution_id"]
        )
        prefix = f"step-{step:06d}/"
        state.certified_provenance = {
            "execution_id": record.entry["execution_id"],
            "record_pack_sha256": record.entry["record_pack_sha256"],
            "action_offset": record.supervision["execution"]["action_offset"],
            "state": self._pack._json(prefix + "state.json"),
            "view": self._pack._json(prefix + "view.json"),
            "state_sha256": hashlib.sha256(
                self._pack.archive.read(prefix + "state.json")
            ).hexdigest(),
            "view_sha256": hashlib.sha256(
                self._pack.archive.read(prefix + "view.json")
            ).hexdigest(),
            "source_crs_sha256": record.supervision["execution"]["provenance"][
                "crs_sha256"
            ],
            "verified_pointer_targets": {},
        }
        for target, association in zip(
            record.supervision["pointer_targets"],
            record.overlay["pointer_associations"],
        ):
            if target["action_index"] != action_index:
                continue
            if not self._use_published_overlay:
                verify_pointer_state(target, association, state, self._pack)
            state.certified_provenance["verified_pointer_targets"][
                target["position"]
            ] = canonical_digest(target)
            bank = record.supervision["candidate_banks"][target["candidate_bank"]]
            require(
                [c["key"] for c in bank["candidates"]]
                == [
                    c["key"]
                    for c in state.certified_provenance["state"]["candidates"][
                        target["kind"]
                    ]
                ],
                "supervision bank differs from saved Native order",
            )
        return state, brep

    def close(self):
        if self._pack is not None:
            self._pack.close()
        self._pack = None
        self._pack_identity = None
