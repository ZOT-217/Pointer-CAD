"""Record-sharded PCAD inference, with durable outcomes and no GT geometry inputs.

Partition/receipt/merge policy follows scripts/generate_image_point_2gpu.py in
Pointer-CAD-image-point-inference-20261105; CUDA workers remain independent.
"""

import fcntl
import json
import math
import os
from pathlib import Path
import time
from cad_mllm_workspace_paths import local_path

from pcad_extended import CONTRACT

DEFAULT_MAX_ACTIONS = 734
DEFAULT_MAX_TOKENS = 14770
DEFAULT_MAX_CONTEXT = 20992
BN_POLICY = "current_geometry_statistics"


def put(path, value, *, immutable=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    if immutable and path.exists():
        if path.read_text() != data:
            raise ValueError(f"frozen configuration differs: {path}")
        return
    tmp = path.with_suffix(path.suffix + ".partial")
    tmp.write_text(data)
    tmp.replace(path)


def variant_id(record):
    identity = record["identity"]
    if record["source"] == "arcade":
        if identity != ["DeCoDELab/ARCADE", record["record_key"]]:
            raise ValueError("arcade_identity_mismatch")
        return record.get("variant_id", "original")
    if isinstance(identity, list) and len(identity) >= 2:
        return "-".join(identity[-2:])
    return record["variant_id"]


def key(record):
    return [
        record["source"],
        record["record_key"],
        record.get("variant_id") or variant_id(record),
    ]


def sanitize(record, row=None):
    from pcad_extended.conditioning.assets import ordered_rgb

    if record.get("contract") != CONTRACT:
        raise ValueError("strict_supervision_contract_required")
    if row is not None:
        for field in ("source", "record_key", "identity", "split"):
            if row[field] != record[field]:
                raise ValueError("inference_record_identity_mismatch:" + field)
    variant = variant_id(record)
    if row is not None and (row.get("variant_id") or variant_id(row)) != variant:
        raise ValueError("inference_variant_mismatch")
    transform = record["normalization"]["global"]
    if (
        not math.isfinite(transform["scale"])
        or transform["scale"] <= 0
        or len(transform["center"]) != 3
        or not all(math.isfinite(v) for v in transform["center"])
    ):
        raise ValueError("invalid_normalization_sidecar")
    assets = {"rgb": ordered_rgb(record["assets"]["rgb"])}
    if record["assets"].get("pointcloud_surface"):
        assets["pointcloud_surface"] = record["assets"]["pointcloud_surface"]
    return {k: record[k] for k in ("source", "record_key", "identity", "split")} | dict(
        variant_id=variant, assets=assets, normalization={"global": transform}
    )


def select_records(index=None, record=None, *, max_records=None, keys_json=None):
    if record:
        if index or keys_json or max_records:
            raise ValueError("single_record_selection_conflict")
        return [sanitize(json.loads(Path(local_path(record)).read_text()))]
    requested = (
        json.loads(Path(local_path(keys_json)).read_text()) if keys_json else None
    )
    if requested is not None and (
        not isinstance(requested, list)
        or any(not isinstance(k, list) or len(k) != 3 for k in requested)
    ):
        raise ValueError("keys_json_requires_source_record_variant_triples")
    requested_set = {tuple(k) for k in requested} if requested is not None else None
    selected = []
    with Path(local_path(index)).open() as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            if requested_set is not None and tuple(key(row)) not in requested_set:
                continue
            if row.get("status") != "retained" or row.get("contract") != CONTRACT:
                raise ValueError("training_ready_index_required")
            selected.append(
                sanitize(json.loads(Path(local_path(row["path"])).read_text()), row)
            )
            if max_records is not None and len(selected) >= max_records:
                break
    keys = [tuple(key(r)) for r in selected]
    if not keys or len(set(keys)) != len(keys):
        raise ValueError("empty_or_duplicate_cohort")
    if requested_set is not None and set(keys) != requested_set:
        raise ValueError("requested_cohort_not_fully_selected")
    return selected


def checkpoint_identity(path):
    path = Path(path).resolve()
    if path.suffix != ".pt":
        raise ValueError("complete_pt_checkpoint_required")
    st = Path(local_path(path)).stat()
    return dict(path=str(path), bytes=st.st_size, mtime_ns=st.st_mtime_ns)


def load_checkpoint(config, device):
    import torch
    from pcad_extended.networks.checkpoint import FORMAT, load_model_state
    from pcad_extended.networks.model import build_model
    from cad_backbones.qwen35 import load_processor

    path = config["checkpoint"]["path"]
    if checkpoint_identity(path) != config["checkpoint"]:
        raise ValueError("checkpoint_changed_since_preparation")
    # Our own training checkpoints include optimizer/RNG Python objects. mmap
    # keeps optimizer storage off the GPU; only model state is restored.
    saved = torch.load(
        local_path(path), map_location="cpu", weights_only=False, mmap=True
    )
    if saved.get("format") != FORMAT or saved.get("contract") != CONTRACT:
        raise ValueError("strict_DDP_checkpoint_required")
    cfg = saved["config"]
    model_path = local_path(config.get("model") or cfg["model"])
    point_weights = config.get("point_weights") or cfg.get("point_weights")
    if point_weights is not None:
        point_weights = local_path(point_weights)
    if config.get("point_weights") and not cfg.get("point_weights"):
        raise ValueError("cannot_add_point_modality_to_image_checkpoint")
    if config["max_context"] > cfg["max_action_tokens"]:
        raise ValueError("inference_context_exceeds_training_context")
    # The saved image includes CUDA-only FLA/conv extensions. For explicitly
    # requested CPU inference, select HF's CPU implementations at construction.
    from contextlib import nullcontext
    from unittest.mock import patch
    from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen

    cpu = not str(device).startswith("cuda")
    kernels = dict(
        causal_conv1d_fn=None,
        causal_conv1d_update=None,
        chunk_gated_delta_rule=None,
        fused_recurrent_gated_delta_rule=None,
        FusedRMSNormGated=None,
    )
    with patch.multiple(qwen, **kernels) if cpu else nullcontext():
        model = build_model(
            model_path,
            device,
            gradient_checkpointing=False,
            point_weights=point_weights,
            native_bf16=cfg.get("native_bf16", False),
            action_history=cfg.get("action_history", False),
            entity_prefix=cfg.get("entity_prefix", False),
            depth_weight=cfg.get("depth_weight", 0.0),
            require_fast_path=cfg.get("require_fast_path", False) and not cpu,
        )
    load_model_state(model, saved)
    metadata = dict(
        global_step=saved["global_step"],
        training_code_commit=saved.get("code_commit"),
        model=model_path,
        point_weights=point_weights,
        modality="image-point" if point_weights else "image",
        kv_cache=True,
        native_bf16=cfg.get("native_bf16", False),
        bn_policy=BN_POLICY,
    )
    del saved
    return model.eval(), load_processor(model_path), metadata


def committed_rows(path):
    """Preserve completed rows, including failures. Archive only an incomplete tail."""
    if not path.exists():
        return []
    data = path.read_bytes()
    end = data.rfind(b"\n") + 1
    if end < len(data):
        path.with_name(path.name + f".interrupted-{time.time_ns()}").write_bytes(
            data[end:]
        )
        with path.open("r+b") as f:
            f.truncate(end)
    return [json.loads(line) for line in data[:end].splitlines() if line.strip()]


def run_records(
    records, output, config, *, device="cuda:0", resume=False, loader=load_checkpoint
):
    import torch
    from pcad_extended.conditioning.inputs import multimodal_inputs
    from pcad_extended.inference.rollout import rollout

    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".writer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run = dict(config=config, records=records)
        existed = (output / "run.json").exists()
        if existed and not resume:
            raise ValueError("existing_run_requires_resume")
        if not existed and (output / "generations.jsonl").exists():
            raise ValueError("orphan_generation_ledger")
        put(output / "run.json", run, immutable=True)
        completed = committed_rows(output / "generations.jsonl")
        keys = [key(r) for r in records]
        if [r["key"] for r in completed] != keys[: len(completed)]:
            raise ValueError("resume_cohort_order_mismatch")
        if len(completed) < len(records):
            # A model/environment load failure is fatal, never a record failure.
            model, processor, metadata = loader(config, device)
            put(output / "model.json", metadata, immutable=True)
            with (output / "generations.jsonl").open("a") as ledger:
                for i in range(len(completed), len(records)):
                    record = records[i]
                    started = time.monotonic()
                    target = output / "records" / f"{i:06d}-{time.time_ns()}"
                    row = dict(
                        key=key(record),
                        split=record["split"],
                        completed=False,
                        executed=False,
                        valid_brep=False,
                        output=str(target),
                        failure_stage=None,
                    )
                    # I/O failures must not consume the sample as a model error.
                    locators = [*record["assets"]["rgb"]]
                    if metadata["point_weights"]:
                        locators.append(record["assets"]["pointcloud_surface"])
                    if any(
                        str(r.get("path", r.get("archive", ""))).startswith(
                            "/mnt/aoss/"
                        )
                        for r in locators
                    ):
                        mirror = os.environ.get("CAD_MLLM_AOSS_MIRROR", "")
                        if not mirror.startswith("/mnt/afs/"):
                            raise ValueError(
                                "AFS_asset_mirror_required; inference must not read AOSS"
                            )
                    inputs = multimodal_inputs(
                        processor,
                        record,
                        device,
                        use_point=bool(metadata["point_weights"]),
                        entity_prefix=hasattr(model, "entity_prefix"),
                    )
                    model.encode_conditioning(inputs)
                    try:
                        state, bodies = rollout(
                            model,
                            inputs,
                            target,
                            global_transform=record["normalization"]["global"],
                            max_actions=config["max_actions"],
                            max_tokens=config["max_tokens"],
                            max_context=config["max_context"],
                        )
                        exported = json.loads((target / "result.json").read_text())
                        row.update(
                            completed=True,
                            executed=True,
                            valid_brep=exported["valid_brep"],
                            actions=state.step_index,
                            bodies=bodies,
                            artifacts=exported,
                        )
                    except (torch.OutOfMemoryError, OSError, ImportError):
                        raise
                    except Exception as exc:
                        if not isinstance(
                            exc, (ValueError, RuntimeError, ArithmeticError)
                        ) and not type(exc).__module__.startswith(
                            ("OCP.", "cadquery2crs.")
                        ):
                            raise
                        if "CUDA" in str(exc) or "generation_kv_cache_missing" in str(
                            exc
                        ):
                            raise
                        failure = (
                            json.loads((target / "failure.json").read_text())
                            if (target / "failure.json").exists()
                            else {}
                        )
                        row.update(
                            failure_stage=failure.get("stage", "generation"),
                            failure_reason=repr(exc),
                            actions=failure.get("committed_actions", 0),
                            failure=failure,
                        )
                    row["seconds"] = time.monotonic() - started
                    put(target / "record.json", row)
                    ledger.write(json.dumps(row, allow_nan=False) + "\n")
                    ledger.flush()
                    completed.append(row)
                    print(json.dumps(row, allow_nan=False), flush=True)
                    del inputs
        summary = dict(
            records=len(records),
            attempted=len(completed),
            all_records_attempted=len(completed) == len(records),
            completed=sum(r["completed"] for r in completed),
            valid_brep=sum(r["valid_brep"] for r in completed),
            denominator=len(records),
            geometry_quality_evaluated=False,
        )
        put(output / "summary.json", summary)
        return summary
