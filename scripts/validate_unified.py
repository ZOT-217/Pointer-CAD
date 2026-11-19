"""Bounded real multimodal integration minibatches; never runs an epoch."""

import argparse, json, math, time
from dataclasses import replace
from pathlib import Path
import torch
from models.crs_pointercad.backbone_qwen35 import checkpoint_payload
from models.crs_pointercad.unified import factory, validate_config
from models.crs_pointercad.numeric_v2 import ROLES, NumericTargetConfig
from models.crs_pointercad.native_v06 import (
    CertifiedPointerV06Corpus,
    load_v06_selection,
)
from models.crs_pointercad.sketch_v2 import compile_sketch_v2
from models.crs_pointercad.sequence import Stage2QwenCollator
from models.crs_pointercad.training_v05 import (
    training_action_loss_v06,
    _training_action_loss_certified,
)
from models.crs_pointercad.native_v05 import V06
from models.crs_pointercad.selection import teacher_masks


def apply_role_overrides(model, overrides):
    s = model.unified_config["sketch"]
    for field in ("feedback_role_scales", "target_role_scales"):
        s[field].update(overrides.get(field, {}))
    model.unified_config["role_override_receipt"] = overrides
    feedback, target = validate_config(model.unified_config)
    model.numeric_target_config = target
    model.numeric_encoder._config = feedback
    with torch.no_grad():
        for i, r in enumerate(ROLES):
            value = feedback.role_scales.get(
                r,
                {"length": feedback.length_scale, "angle": feedback.angle_scale}.get(
                    r, 1.0
                ),
            )
            model.numeric_encoder.feedback_scales[i] = (
                float("nan") if value is None else value
            )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--initialization", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--role-overrides",
        type=Path,
        default=Path("config/unified/diagnostic-role-overrides.json"),
    )
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    log = a.output / "results.json"
    report = dict(updates=0, cache_reference="full_prefix", rows=[])

    def save():
        log.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")

    def emit(x):
        print(json.dumps(x, allow_nan=False), flush=True)

    torch.set_num_threads(1)
    torch.cuda.set_device(0)
    free, total = torch.cuda.mem_get_info()
    report["gpu"] = dict(name=torch.cuda.get_device_name(), free=free, total=total)
    bundle = factory(a, torch.device("cuda:0"))
    model = bundle["model"]
    processor = bundle["processor"]
    grammar = bundle["grammar"]
    model.language_model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    model.native_activation_checkpoint = True
    report["initialization_id"] = bundle["metadata"]["initialization_id"]
    report["roles"] = json.loads(a.role_overrides.read_text())
    apply_role_overrides(model, report["roles"])
    collator = Stage2QwenCollator(
        processor,
        grammar_vocabulary=grammar,
        stage2_conditioning="multiview_vlm",
        sketch_version=model.sketch_version,
    )
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=1e-4
    )
    assert all(
        any(p is q for g in optimizer.param_groups for q in g["params"])
        for p in model.brep.graph_encoder.parameters()
    )
    baseline = load_v06_selection(
        "/mnt/afs/L202500475/experiment/pointer-v06-b4-train2k-20261021/data-smoke/selection.json"
    )
    pointer_root = Path(
        "/mnt/afs/L202500475/experiment/pointer-pre500k-20261102/cohort"
    )
    sel = json.loads((pointer_root / "selection.json").read_text())
    man = json.loads((pointer_root / "manifest.json").read_text())
    rows = sel["records"] + sel["development_records"]
    lookup = {tuple(r["identity"]): r for r in rows}
    jobs = []
    base_row = next(
        r for r in baseline["records"] if r["identity"][1] == "sample-20329"
    )
    jobs.extend(
        (baseline, base_row, i, "Sketch" if i == 0 else "later-Sketch") for i in [0, 2]
    )
    edge = next(
        r
        for r in man["train"]
        if r["bucket"].startswith("medium") and r["operation"] == "<sf>"
    )
    boolean = next(r for r in man["train"] if r["operation"] == "<sbool>")
    # Find a paired action from the already bounded cohort only.
    paired = None
    for r in man["train"] + man["heldout"]:
        if r["operation"] != "<sc>":
            continue
        row = lookup[tuple(r["identity"])]
        root = Path(sel.get("_overlay_root", sel.get("overlay_root", pointer_root)))
        superv = json.loads((root / row["overlay"]).read_text())["supervision"]
        ts = [t for t in superv["pointer_targets"] if t["action_index"] == r["action"]]
        if any(t["kind"] == "FACE" for t in ts) and any(
            t["kind"] == "EDGE" for t in ts
        ):
            paired = r
            break
    if paired is None:
        report["paired_coverage"] = (
            "No real paired action in 136 records of the existing diagnostic cohort; schema fixture validated separately."
        )
    for r, label in [
        (edge, "EDGE"),
        *(([(paired, "EDGE-FACE")]) if paired else []),
        (boolean, "Boolean"),
        (max(man["stress"], key=lambda r: r["bank"]), "large-bank"),
    ]:
        jobs.append((sel, lookup[tuple(r["identity"])], r["action"], label))
    for selection, row, action, label in jobs:
        started = time.perf_counter()
        key = tuple(row["identity"])
        corpus = CertifiedPointerV06Corpus(
            dict(selection, records=[row]), split="train"
        )
        try:
            old = corpus.records[key].supervision
            new = compile_sketch_v2(old)
            corpus.records[key] = replace(corpus.records[key], supervision=new)
            sequence = corpus.collate_record(key, collator)
            state, brep = corpus.state_for(key, action)
            assert sequence.image_grid_thw.shape[0] == 8
            with torch.no_grad():
                visual = model.encode_visual(
                    sequence.pixel_values, sequence.image_grid_thw
                ).detach()
            model.train()
            optimizer.zero_grad(set_to_none=True)
            before = {
                n: p.detach().clone()
                for n, p in model.named_parameters()
                if n.startswith("brep.graph_encoder.")
            }
            loss, metrics = training_action_loss_v06(
                model,
                sequence,
                new,
                action,
                state,
                brep,
                visual_features=visual,
                collect_metrics=False,
            )
            if not torch.isfinite(loss):
                raise ValueError("nonfinite loss")
            loss.backward()
            groups = {}
            for group, predicate in [
                ("gnn", lambda n: n.startswith("brep.graph_encoder.")),
                ("numeric", lambda n: n.startswith("numeric_encoder.")),
                ("lora", lambda n: "lora_" in n),
                ("pointer", lambda n: n.startswith("query_heads.")),
            ]:
                params = [(n, p) for n, p in model.named_parameters() if predicate(n)]
                groups[group] = dict(
                    total=len(params),
                    gradients=sum(p.grad is not None for n, p in params),
                    nonzero=sum(
                        p.grad is not None and bool(p.grad.abs().sum())
                        for n, p in params
                    ),
                    norm=math.sqrt(
                        sum(
                            float(p.grad.float().square().sum())
                            for n, p in params
                            if p.grad is not None
                        )
                    ),
                )
            assert all(
                torch.isfinite(p.grad).all()
                for p in model.parameters()
                if p.grad is not None
            )
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            model.query_heads.clamp_parameters()
            report["updates"] += 1
            changes = {
                n: dict(
                    gradient=p.grad is not None and bool(p.grad.abs().sum()),
                    changed=not torch.equal(before[n], p.detach()),
                    update_norm=float((p.detach() - before[n]).float().norm()),
                )
                for n, p in model.named_parameters()
                if n in before
            }
            # Verify full-bank identity/masking and graph feedback dataflow, no update.
            model.eval()
            kw = _training_action_loss_certified(
                model,
                sequence,
                new,
                action,
                state,
                brep,
                expected_version=V06,
                visual_features=visual,
                prepare_only=True,
            )
            with torch.no_grad():
                out = model.forward_ragged(**kw)
                masks, _, _ = teacher_masks(
                    out.pointer_specs_by_example[0],
                    out.candidate_banks_by_example[0],
                    no_repeat=True,
                    remaining_set=False,
                )
                for logits, mask in zip(out.pointer_logits, masks):
                    assert torch.equal(torch.isfinite(logits).cpu(), mask.cpu())
                diffs = []
                for spec, bank in zip(
                    out.pointer_specs_by_example[0], out.candidate_banks_by_example[0]
                ):
                    idx = spec["target_index"]
                    model.gnn_feedback_mode = "graph_enriched"
                    enriched = model.feedback_for(spec["pointer_type"], bank, idx)
                    model.gnn_feedback_mode = "raw"
                    raw = model.feedback_for(spec["pointer_type"], bank, idx)
                    model.gnn_feedback_mode = "graph_enriched"
                    diffs.append(float((enriched - raw).float().norm()))
                if label == "EDGE":
                    assert any(d > 0 for d in diffs)
                    assert all(v["gradient"] and v["changed"] for v in changes.values())
            result = dict(
                label=label,
                identity=list(key),
                action=action,
                views=8,
                loss=float(loss.detach()),
                gradient_norm=float(norm),
                groups=groups,
                gnn_parameters=changes,
                graph_feedback_delta_norms=diffs,
                bank_sizes=[len(b) for b in out.candidate_banks],
                candidate_keys_aligned=True,
                no_repeat_masks=True,
                numeric_slots=len(kw.get("numeric_feedback", [[]])[0]),
                seconds=time.perf_counter() - started,
            )
            report["rows"].append(result)
            save()
            emit(result)
            if label == "later-Sketch":
                from models.crs_pointercad.inference_v06 import ModelPredictorV06

                # Cached/full-prefix numerical diagnostic uses exact same SI slots.
                specs = kw["pointer_specs"][0]
                if specs:
                    values = []
                    for cache in [False, True]:
                        choices, logits = model.inference_pointer_decode(
                            kw["input_ids"],
                            kw["attention_mask"],
                            state,
                            [s["position"] for s in specs],
                            [s["pointer_type"] for s in specs],
                            breps=[brep],
                            feedback_positions=[s["feedback_position"] for s in specs],
                            selection_roles=[s["selection_role"] for s in specs],
                            use_cache=cache,
                            return_logits=True,
                            image_grid_thw=kw["image_grid_thw"],
                            visual_token_positions=kw["visual_token_positions"][0],
                            context_position=kw["context_positions"][0],
                            visual_features=visual,
                            numeric_feedback=kw["numeric_feedback"][0],
                        )
                        values.append([x.detach().float().cpu() for x in logits])
                    report["cache_pointer_max_delta"] = max(
                        float((a - b).abs().max()) for a, b in zip(*values)
                    )
                    save()
            del loss, out, kw, visual, sequence, state, brep, before
        finally:
            corpus.close()
    # Official loader roundtrip, including all trainables and BN buffers.
    saved = checkpoint_payload(model, list(grammar), global_step=report["updates"])
    torch.save(saved, a.output / "smoke.pt")
    from scripts.infer_pointer_v06 import load_model

    del optimizer, model
    torch.cuda.empty_cache()
    loaded, labels, step = load_model(a.output / "smoke.pt", torch.device("cuda:0"))
    assert step == report["updates"]
    state = loaded.state_dict()
    assert all(torch.equal(state[n].cpu(), v) for n, v in saved["model"].items())
    report["checkpoint_reload"] = dict(
        exact=True, tensors=len(saved["model"]), step=step
    )
    save()
    emit(dict(complete=True, updates=report["updates"]))


if __name__ == "__main__":
    main()
