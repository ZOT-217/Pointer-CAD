#!/usr/bin/env python3
"""Bounded Qwen3.5 B+ acceptance probes; persistent receipts for every phase."""

from __future__ import annotations
import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import time
import traceback
import torch
import transformers
from transformers import AutoProcessor
from models.crs_pointercad import CRSExpandedPointerCAD, Stage2QwenCollator
from models.crs_pointercad.backbone_qwen35 import (
    initialize_task_heads,
    lora_report,
    load_processor,
    build_model,
)
from models.crs_pointercad.native_v06 import (
    CertifiedPointerV06Corpus,
    load_v06_selection,
)
from models.crs_pointercad.training_v05 import (
    training_action_loss_v06,
    action_inputs_v05,
)
from models.crs_pointercad.inference_v06 import ModelPredictorV06, CadWorkerClient

DEFAULT_MODEL = "/mnt/afs/L202500475/outputs/model/base/Qwen3.5-2B"
DEFAULT_SELECTION = "/mnt/afs/L202500475/experiment/pointer-v06-b4-train2k-20261021/data-smoke/selection.json"


def build_qwen35_model(grammar, device, *, model_path=DEFAULT_MODEL, vision_lora=False):
    model = build_model(grammar, device, model_path=model_path, vision_lora=vision_lora)
    # Dropout-free comparison is an experiment control, not a training default.
    for module in model.base_model.modules():
        if hasattr(module, "lora_dropout"):
            for dropout in module.lora_dropout.values():
                dropout.p = 0
    return model


def compare(actual, expected, atol=0.08, rtol=0.03):
    a, b = actual.float(), expected.float()
    return dict(
        allclose=bool(torch.allclose(a, b, atol=atol, rtol=rtol)),
        max_abs=float((a - b).abs().max()),
        relative_l2=float((a - b).norm() / b.norm().clamp_min(1e-12)),
        atol=atol,
        rtol=rtol,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--selection", default=DEFAULT_SELECTION)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--checkpoint", type=Path)
    ap.add_argument("--qwen35-checkpoint", type=Path)
    ap.add_argument("--vision-lora", action="store_true")
    ap.add_argument(
        "--fp32-reference",
        type=Path,
        help="reuse a successful same-backbone FP32 diagnostic receipt",
    )
    ap.add_argument(
        "--phase", choices=["forward", "all", "vision", "decode"], default="all"
    )
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    report = {
        "model": args.model,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
    }

    def save():
        (args.output / "results.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )

    @contextmanager
    def phase(name):
        print("START", name, flush=True)
        started = time.perf_counter()
        try:
            yield
            torch.cuda.synchronize()
            report.setdefault("seconds", {})[name] = time.perf_counter() - started
            print("PASS", name, report["seconds"][name], flush=True)
        except Exception:
            report["failure"] = {"phase": name, "traceback": traceback.format_exc()}
            raise
        finally:
            save()

    torch.manual_seed(20261102)
    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(device)
    report["gpu"] = {"name": props.name, "bytes": props.total_memory}
    with phase("load"):
        selection = load_v06_selection(args.selection)
        # Existing four-record smoke manifest; consume just one certified record.
        selection["records"] = selection["records"][:1]
        corpus = CertifiedPointerV06Corpus(selection, split="train")
        key = next(iter(corpus.records))
        supervision = corpus.records[key].supervision
        labels = supervision["grammar_vocabulary"]
        grammar = {s: i for i, s in enumerate(labels)}
        processor = load_processor(args.model)
        collator = Stage2QwenCollator(processor, grammar_vocabulary=grammar)
        seq = corpus.collate_record(key, collator)
        if args.qwen35_checkpoint:
            from scripts.infer_pointer_v06 import load_model

            model, loaded_labels, step = load_model(args.qwen35_checkpoint, device)
            assert list(loaded_labels) == list(labels)
            report["reloaded_step"] = step
        else:
            model = build_qwen35_model(
                grammar, device, model_path=args.model, vision_lora=args.vision_lora
            ).eval()
        report["config"] = model.training_config()
        report["loading_info"] = {
            k: sorted(v) if isinstance(v, set) else v
            for k, v in model.base_model.pointercad_loading_info.items()
        }
        report["image_grids"] = seq.image_grid_thw.tolist()
        report["token_mapping"] = {
            s: processor.tokenizer.convert_tokens_to_ids(s)
            for s in ("<|image_pad|>", "<|vision_start|>", "<|vision_end|>")
        }
        report["sample"] = list(key)
    if args.phase == "vision":
        if not args.vision_lora:
            raise ValueError("--phase vision requires --vision-lora")
        with phase("vision_backward"):
            model.train()
            model.language_model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
            model.vision_model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
            optimizer = torch.optim.AdamW(
                [p for p in model.parameters() if p.requires_grad], lr=1e-5
            )
            rows = []
            torch.cuda.reset_peak_memory_stats()
            for action in (0, 1):
                optimizer.zero_grad(set_to_none=True)
                state, brep = corpus.state_for(key, action)
                before = model.vision_forward_count
                started = time.perf_counter()
                loss, _ = training_action_loss_v06(
                    model,
                    seq,
                    supervision,
                    action,
                    state,
                    brep,
                    visual_features=None,
                    collect_metrics=False,
                )
                loss.backward()
                active = []
                for name, p in model.base_model.named_parameters():
                    if p.requires_grad:
                        assert p.grad is not None and torch.isfinite(p.grad).all(), name
                        if p.grad.abs().sum() > 0:
                            active.append(name)
                assert any("visual" in n and "lora_B" in n for n in active)
                assert model.vision_forward_count == before + 1
                norm = torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], 1.0
                )
                optimizer.step()
                torch.cuda.synchronize()
                assert torch.isfinite(loss) and torch.isfinite(norm)
                rows.append(
                    {
                        "action": action,
                        "loss": float(loss.detach()),
                        "gradient_norm": float(norm),
                        "seconds": time.perf_counter() - started,
                        "nonzero_gradient_parameters": active,
                        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                    }
                )
                report["vision_training"] = rows
                save()
        report["status"] = "passed_vision_backward"
        corpus.close()
        save()
        return
    if args.phase == "decode":
        grid = seq.image_grid_thw.to(device)
        with torch.no_grad():
            features = model.encode_visual(seq.pixel_values.to(device), grid)
    else:
        with phase("one_and_eight_views"), torch.no_grad():
            grid = seq.image_grid_thw.to(device)
            pixels = seq.pixel_values.to(device)
            features = model.encode_visual(pixels, grid)
            first_patches = int(grid[0].prod())
            first = model.encode_visual(pixels[:first_patches], grid[:1])
            report["one_view_shape"] = list(first.shape)
            report["eight_view_shape"] = list(features.shape)
            report["view0_batched_parity"] = compare(first, features[: len(first)])
            # Check all eight against separately encoded views, so feature order and
            # boundaries are tested independently of total token count.
            offset = 0
            feature_offset = 0
            view_checks = []
            for i, g in enumerate(grid):
                n = int(g.prod())
                m = n // 4
                single = (
                    first
                    if i == 0
                    else model.encode_visual(
                        pixels[offset : offset + n], grid[i : i + 1]
                    )
                )
                view_checks.append(
                    compare(single, features[feature_offset : feature_offset + m])
                )
                offset += n
                feature_offset += m
            report["ordered_views"] = view_checks
            assert all(v["allclose"] for v in view_checks)
            ids = seq.input_ids[: seq.conditioning_end].unsqueeze(0).to(device)
            mask = torch.ones_like(ids)
            positions = model._vlm_position_ids(ids, mask, grid)
            official, _ = model.base_model.model.get_rope_index(
                ids,
                (ids == model.base_model.config.image_token_id).long(),
                grid,
                attention_mask=mask,
            )
            assert torch.equal(positions[1:], official)
            report["position_shape"] = list(positions.shape)
            state, _ = corpus.state_for(key, 0)
            emb, _ = model._prepare_embeddings(
                ids,
                state,
                attention_mask=mask,
                image_grid_thw=grid,
                visual_features=features,
                context_position=seq.context_position,
                visual_token_positions=seq.visual_token_positions,
            )
            image_mask = ids == model.base_model.config.image_token_id
            assert torch.equal(emb[image_mask], features.to(emb.dtype))
            full = model._backbone_forward(emb, mask, positions).last_hidden_state
            changed = emb.clone()
            changed[image_mask] = 0
            other = model._backbone_forward(changed, mask, positions).last_hidden_state
            report["image_influence_last_hidden_l2"] = float(
                (full[:, -1] - other[:, -1]).float().norm()
            )
            assert report["image_influence_last_hidden_l2"] > 0
        with phase("action_prefix_and_hybrid_cache"), torch.no_grad():
            action = seq.action_boundaries[0].action_index
            ids, mask, _ = action_inputs_v05(seq, action, device=device)
            state, _ = corpus.state_for(key, action)
            emb, _ = model._prepare_embeddings(
                ids,
                state,
                attention_mask=mask,
                image_grid_thw=grid,
                visual_features=features,
                context_position=seq.context_position,
            )
            positions = model._vlm_position_ids(ids, mask, grid)
            full = model._backbone_forward(emb, mask, positions).last_hidden_state
            # Full complete action, prefill, one-token append, multi-token append.
            prefill = seq.conditioning_end
            boundaries = [
                prefill,
                prefill + 1,
                min(prefill + 8, ids.shape[1]),
                ids.shape[1],
            ]
            past = None
            start = 0
            outputs = []
            checks = []
            for end in sorted(set(boundaries)):
                out = model._backbone_forward(
                    emb[:, start:end],
                    mask[:, :end],
                    positions[..., start:end],
                    use_cache=True,
                    past_key_values=past,
                    cache_position=torch.arange(start, end, device=device),
                )
                outputs.append(out.last_hidden_state)
                past = out.past_key_values
                checks.append(
                    {
                        "start": start,
                        "end": end,
                        **compare(out.last_hidden_state, full[:, start:end]),
                    }
                )
                assert past.get_seq_length() == end
                start = end
            report["cache_parity"] = checks
            report["cache_layers"] = [
                {
                    "type": type(l).__name__,
                    "conv": list(l.conv_states.shape)
                    if getattr(l, "conv_states", None) is not None
                    else None,
                    "recurrent_dtype": str(l.recurrent_states.dtype)
                    if getattr(l, "recurrent_states", None) is not None
                    else None,
                    "recurrent": list(l.recurrent_states.shape)
                    if getattr(l, "recurrent_states", None) is not None
                    else None,
                    "keys": list(l.keys.shape)
                    if getattr(l, "keys", None) is not None
                    else None,
                }
                for l in past.layers
            ]
            # BF16 chunk shape changes round every projection differently. Record
            # strict elementwise parity separately and require FP32 diagnostic parity
            # before accepting a norm-bounded BF16 result.
            report["bf16_elementwise_parity"] = all(c["allclose"] for c in checks)
            if not report["bf16_elementwise_parity"] and args.fp32_reference:
                previous = json.loads(args.fp32_reference.read_text())
                assert (
                    previous["model"] == args.model
                    and previous["transformers"] == transformers.__version__
                )
                assert previous["fp32_cache_parity"] and all(
                    c["allclose"] for c in previous["fp32_cache_parity"]
                )
                report["reused_fp32_reference"] = str(args.fp32_reference.resolve())
            elif not report["bf16_elementwise_parity"]:
                original_dtypes = {
                    n: p.dtype for n, p in model.language_model.named_parameters()
                }
                model.language_model.float()
                full32 = model._backbone_forward(
                    emb.float(), mask, positions
                ).last_hidden_state
                past32 = None
                start32 = 0
                checks32 = []
                for end in sorted(set(boundaries)):
                    out = model._backbone_forward(
                        emb[:, start32:end].float(),
                        mask[:, :end],
                        positions[..., start32:end],
                        use_cache=True,
                        past_key_values=past32,
                        cache_position=torch.arange(start32, end, device=device),
                    )
                    checks32.append(
                        compare(
                            out.last_hidden_state,
                            full32[:, start32:end],
                            atol=1e-3,
                            rtol=1e-3,
                        )
                    )
                    past32 = out.past_key_values
                    start32 = end
                report["fp32_cache_parity"] = checks32
                assert all(c["allclose"] for c in checks32)
                del past32, full32, out
                for n, p in model.language_model.named_parameters():
                    p.data = p.data.to(original_dtypes[n])
            assert all(c["relative_l2"] < 0.035 for c in checks)
            del past, full, outputs, emb
            torch.cuda.empty_cache()
    if args.phase == "forward":
        save()
        return
    if args.phase != "decode":
        with phase("old_heads_control"):
            prefixes = ("grammar_head.", "numeric_heads.", "query_heads.", "feedback.")
            fresh = {
                n: p.detach().clone()
                for n, p in model.state_dict().items()
                if n.startswith(prefixes)
            }
            control = []
            with torch.no_grad():
                for variant in ("fresh", "old"):
                    if variant == "old":
                        if args.checkpoint is None:
                            report["head_comparison"] = "old checkpoint not provided"
                            break
                        report["head_import"] = initialize_task_heads(
                            model, args.checkpoint
                        )
                    values = []
                    components = []
                    for action in (0, 1, 2):
                        state, brep = corpus.state_for(key, action)
                        loss, metrics = training_action_loss_v06(
                            model,
                            seq,
                            supervision,
                            action,
                            state,
                            brep,
                            visual_features=features,
                            collect_metrics=False,
                        )
                        values.append(float(loss))
                        components.append(
                            {
                                k: float(v)
                                for k, v in metrics.items()
                                if isinstance(v, torch.Tensor) and v.numel() == 1
                            }
                        )
                    control.append(
                        {
                            "initialization": variant,
                            "action_losses": values,
                            "components": components,
                        }
                    )
            model.load_state_dict(fresh, strict=False)
            report["head_comparison"] = control
            del fresh
        with phase("training"):
            model.train()
            model.language_model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
            optimizer = torch.optim.AdamW(
                [p for p in model.parameters() if p.requires_grad], lr=1e-5
            )
            rows = []
            active = set()
            nonzero = set()
            torch.cuda.reset_peak_memory_stats()
            for action in [0, 1, 2]:
                state, brep = corpus.state_for(key, action)
                optimizer.zero_grad(set_to_none=True)
                t = time.perf_counter()
                # Trainable vision must be recomputed inside the action forward.
                loss, _ = training_action_loss_v06(
                    model,
                    seq,
                    supervision,
                    action,
                    state,
                    brep,
                    visual_features=None if args.vision_lora else features,
                    collect_metrics=False,
                )
                assert torch.isfinite(loss)
                loss.backward()
                for name, p in model.named_parameters():
                    if p.grad is not None:
                        assert torch.isfinite(p.grad).all(), name
                        active.add(name)
                        if p.grad.abs().sum() > 0:
                            nonzero.add(name)
                norm = torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], 1.0
                )
                assert torch.isfinite(norm)
                optimizer.step()
                torch.cuda.synchronize()
                rows.append(
                    {
                        "action": action,
                        "loss": float(loss.detach()),
                        "gradient_norm": float(norm),
                        "seconds": time.perf_counter() - t,
                        "allocated_bytes": torch.cuda.memory_allocated(),
                        "peak_bytes": torch.cuda.max_memory_allocated(),
                    }
                )
                report["training"] = rows
                save()
            report["gradient_parameters"] = sorted(active)
            report["nonzero_gradient_parameters"] = sorted(nonzero)
            report["trainable_without_gradient"] = sorted(
                n
                for n, p in model.named_parameters()
                if p.requires_grad and n not in active
            )
            assert all(
                n in active
                for n, p in model.base_model.named_parameters()
                if p.requires_grad
                for n in ["base_model." + n]
            )
            model.language_model.gradient_checkpointing_disable()
            del optimizer
            model.eval()
    with phase("action_generation_and_feedback"), torch.no_grad():
        from models.crs_pointercad.contracts import PointerType
        from scripts.train_pointer_v05_scaleup import uvnet_bn_batch_stats

        # Actual B+ decoder, real Native state and candidate encoders. Keep a
        # matched prescribed prefix for comparisons after model decisions.
        state, brep = corpus.state_for(key, 2)
        with uvnet_bn_batch_stats(model, True):
            native_maps = model._native_maps((state,), [brep])[0]
        prefix = seq.input_ids[: seq.conditioning_end].unsqueeze(0).to(device)
        prefix_emb, _ = model._prepare_embeddings(
            prefix,
            state,
            attention_mask=torch.ones_like(prefix),
            native_maps=native_maps,
            image_grid_thw=grid,
            visual_features=features,
            context_position=seq.context_position,
        )
        predictors = [
            ModelPredictorV06(model, processor, labels, use_cache=cache)
            for cache in (False, True)
        ]
        for pred in predictors:
            pred.prefix_ids = prefix[0].tolist()
            pred.image_grid = grid
            pred.prefix_embeddings = prefix_emb
            pred.state = state
            pred.native_maps = native_maps
            pred.banks = {}
        checks = []

        def check(site):
            h = [p._hidden() for p in predictors]
            checks.append(
                {
                    "site": site,
                    **compare(h[1], h[0]),
                    "grammar_argmax_equal": bool(
                        model.grammar_head(h[1].float()).argmax()
                        == model.grammar_head(h[0].float()).argmax()
                    ),
                }
            )
            assert checks[-1]["relative_l2"] < 0.035
            projections = {
                "grammar": model.grammar_head,
                "scalar": model.numeric_heads.scalar,
                **dict(model.numeric_heads.records.items()),
            }
            outputs = {
                name: compare(head(h[1].float()), head(h[0].float()))
                for name, head in projections.items()
            }
            checks[-1]["task_heads"] = outputs
            assert all(
                v["allclose"] or v["relative_l2"] < 0.035 for v in outputs.values()
            )
            if "FACE" in predictors[0].banks:
                bank = predictors[0].banks["FACE"]
                scores = [model.query_heads.score(x, bank, PointerType.FACE) for x in h]
                checks[-1]["pointer_scores"] = compare(scores[1], scores[0])
                assert checks[-1]["pointer_scores"]["allclose"]

        check("image_prefill")
        for atom in ("<ss>", "BODY", "FACE", "<face_ptr>"):
            for pred in predictors:
                pred._append_atom(atom)
        check("pointer_marker")
        selected = [p.pointer("FACE", "support") for p in predictors]
        report["selected_pointer"] = selected
        assert selected[0] == selected[1]
        for pred in predictors:
            pred._append_atom("<frame>")
        check("pointer_feedback")
        # Numeric model outputs are emitted and tokenized through the production
        # method; their differing BF16 serializations are reported separately.
        numeric = [p.numeric_atom("LENGTH") for p in predictors]
        report["numeric_generated"] = numeric
        report["numeric_value_parity"] = compare(
            torch.tensor(float(numeric[1])), torch.tensor(float(numeric[0]))
        )
        assert report["numeric_value_parity"]["allclose"]
        ref = predictors[0]
        cached = predictors[1]
        # Align to the actual uncached model output before testing cache parity.
        cached.action_ids = list(ref.action_ids)
        cached.action_embeddings = list(ref.action_embeddings)
        cached.action_atoms = list(ref.action_atoms)
        check("numeric_feedback")
        chosen = [p.grammar_atom(("<sp>", "<se>")) for p in predictors]
        report["generated_grammar"] = chosen
        assert chosen[0] == chosen[1]
        check("generated_grammar")
        report["action_feedback_parity"] = checks
        report["generation_decisions"] = [p.decisions for p in predictors]
    with phase("live_complete_translation"), torch.no_grad():
        # Prescribe a legal operation family only. BODY selection and VECTOR3
        # values come from actual heads, feedback and hybrid cached decoding.
        sample = Path(selection["records"][0]["image_manifest"]).parents[2]
        crs = sample / "variants/000-v000/representations/crs.json"
        pred = ModelPredictorV06(model, processor, labels, use_cache=True)
        pred.prepare([sample / f"modalities/images/view_{i:02d}.png" for i in range(8)])
        with CadWorkerClient(
            cad_python="/root/miniconda/envs/cadquery2crs/bin/python",
            b3_source="/mnt/afs/L202500475/outputs/data/legacy/worktree-artifacts/cadquery2crs-b3-v06-crs-byte-identity-20261021",
            grammar_runtime="cached",
        ) as worker:
            worker.request("init", prefix_crs=str(crs), prefix_actions=2)
            response = worker.request("begin_action")
            pred.start_action(response["snapshot"], response["summary"])
            grammar_atoms = iter(
                ("<st>", "<body_ptr>", "TranslateTransform", "<vec>", "<es>")
            )
            atoms = []
            pointer_rows = []
            for _ in range(20):
                decision = response["decision"]
                if decision["category"] == "grammar":
                    intended = next(grammar_atoms)
                    assert intended in decision["choices"], decision
                    atom = pred.grammar_atom((intended,))
                elif decision["category"] == "numeric":
                    atom = pred.numeric_atom(decision["numeric_kind"])
                else:
                    raise AssertionError(decision)
                atoms.append(atom)
                response = worker.request("advance", atom=atom)
                pending = response.get("decision")
                if pending and pending["category"] == "pointer":
                    selected = pred.pointer(pending["kind"], pending["role"])
                    pointer_rows.append(selected)
                    response = worker.request("bind", kind=pending["kind"], **selected)
                    pred.forced_atoms(response["forced_atoms"])
                if atom == "<es>":
                    committed = worker.request("commit")
                    report["live_action"] = {
                        "atoms": atoms,
                        "pointers": pointer_rows,
                        "committed": True,
                        "feature_id": committed["feature_id"],
                        "decisions": pred.decisions,
                        "scope": "prescribed TranslateTransform grammar; model BODY and VECTOR3",
                    }
                    break
            else:
                raise AssertionError("bounded generated translation did not complete")
    report["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
    from models.crs_pointercad.backbone_qwen35 import checkpoint_payload

    if args.phase == "all":
        torch.save(
            checkpoint_payload(model, labels, global_step=3),
            args.output / "qwen35-smoke-step3.pt",
        )
    report["status"] = "passed_requested_phases"
    corpus.close()
    save()


if __name__ == "__main__":
    main()
