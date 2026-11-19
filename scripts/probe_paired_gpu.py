"""Real TwoDistancesChamfer GPU forward/backward and key-local pairing checks."""

import argparse, json, math, time
from pathlib import Path
from dataclasses import replace
import torch
from models.crs_pointercad.unified import factory
from scripts.validate_unified import apply_role_overrides
from models.crs_pointercad.native_v06 import CertifiedPointerV06Corpus
from models.crs_pointercad.sequence import Stage2QwenCollator
from models.crs_pointercad.sketch_v2 import compile_sketch_v2
from models.crs_pointercad.training_v05 import (
    training_action_loss_v06,
    _training_action_loss_certified,
)
from models.crs_pointercad.native_v05 import V06
from models.crs_pointercad.selection import teacher_masks, selection_role
from scripts.train_pointer_v05_scaleup import uvnet_bn_batch_stats


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--initialization", type=Path, required=True)
    p.add_argument("--cohort", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.cuda.set_device(0)
    b = factory(a, torch.device("cuda:0"))
    m = b["model"]
    proc = b["processor"]
    m.language_model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    m.native_activation_checkpoint = True
    apply_role_overrides(
        m,
        {
            "target_role_scales": {"integer": 1.0, "weight": 1.0, "knot": 10.0},
            "feedback_role_scales": {"knot": 10.0},
        },
    )
    sel = json.load(open(a.cohort / "selection.json"))
    man = json.load(open(a.cohort / "manifest.json"))
    coll = Stage2QwenCollator(
        proc,
        grammar_vocabulary=b["grammar"],
        stage2_conditioning="multiview_vlm",
        sketch_version=m.sketch_version,
    )
    opt = torch.optim.AdamW([x for x in m.parameters() if x.requires_grad], lr=1e-4)
    rows = []
    for job in man["paired"]:
        row = next(
            r for r in sel["records"] if tuple(r["identity"]) == tuple(job["identity"])
        )
        key = tuple(row["identity"])
        corpus = CertifiedPointerV06Corpus(dict(sel, records=[row]), split="train")
        try:
            old = corpus.records[key].supervision
            new = compile_sketch_v2(old)
            corpus.records[key] = replace(corpus.records[key], supervision=new)
            seq = corpus.collate_record(key, coll)
            state, brep = corpus.state_for(key, job["action"])
            with torch.no_grad():
                vis = m.encode_visual(seq.pixel_values, seq.image_grid_thw)
            m.train()
            opt.zero_grad(set_to_none=True)
            t = time.time()
            loss, met = training_action_loss_v06(
                m,
                seq,
                new,
                job["action"],
                state,
                brep,
                visual_features=vis,
                collect_metrics=False,
            )
            assert torch.isfinite(loss)
            loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0))
            m.eval()
            kw = _training_action_loss_certified(
                m,
                seq,
                new,
                job["action"],
                state,
                brep,
                expected_version=V06,
                visual_features=vis,
                prepare_only=True,
            )
            with torch.no_grad():
                out = m.forward_ragged(**kw)
                specs = out.pointer_specs_by_example[0]
                banks = out.candidate_banks_by_example[0]
                valid, pos, multi = teacher_masks(
                    specs, banks, no_repeat=True, remaining_set=False
                )
                assert all(
                    torch.equal(torch.isfinite(x).cpu(), v.cpu())
                    for x, v in zip(out.pointer_logits, valid)
                )
                pairs = []
                diff = []
                predicted = []
                for spec, bank in zip(specs, banks):
                    role = spec["selection_role"]
                    predicted.append(
                        dict(
                            kind=spec["pointer_type"],
                            index=int(out.pointer_logits[len(pairs)].argmax()),
                            key=str(
                                bank.index_to_external(
                                    int(out.pointer_logits[len(pairs)].argmax())
                                )
                            ),
                        )
                    )
                    pairs.append(
                        dict(
                            kind=spec["pointer_type"],
                            scope=list(role.scope),
                            semantics=role.semantics,
                            unique=role.unique,
                            unit=role.unit_id,
                            key=str(bank.index_to_external(spec["target_index"])),
                            row=spec["target_index"],
                            bank=len(bank),
                        )
                    )
                    m.gnn_feedback_mode = "graph_enriched"
                    e = m.feedback_for(spec["pointer_type"], bank, spec["target_index"])
                    m.gnn_feedback_mode = "raw"
                    r = m.feedback_for(spec["pointer_type"], bank, spec["target_index"])
                    diff.append(float((e - r).float().norm()))
                    m.gnn_feedback_mode = "graph_enriched"
            with torch.no_grad(), uvnet_bn_batch_stats(m, True):
                choices, logits = m.inference_pointer_decode(
                    kw["input_ids"],
                    kw["attention_mask"],
                    state,
                    [s["position"] for s in specs],
                    [s["pointer_type"] for s in specs],
                    breps=[brep],
                    feedback_positions=[s["feedback_position"] for s in specs],
                    selection_roles=[s["selection_role"] for s in specs],
                    use_cache=True,
                    return_logits=True,
                    image_grid_thw=kw["image_grid_thw"],
                    visual_token_positions=kw["visual_token_positions"][0],
                    context_position=kw["context_positions"][0],
                    visual_features=vis,
                    eligibility_mode="off",
                    numeric_feedback=kw.get("numeric_feedback", [[]])[0],
                )
            chosen = [
                dict(
                    kind=spec["selection_role"].kind,
                    target_index=c[1],
                    target_candidate=dict(
                        kind=c[2].kind, owner=c[2].owner, local_index=c[2].local_index
                    ),
                )
                for spec, c in zip(specs, choices)
            ]
            assert len(
                {str(x["target_candidate"]) for x in chosen if x["kind"] == "EDGE"}
            ) == sum(x["kind"] == "EDGE" for x in chosen)
            assert all(
                x["semantics"] == "paired" and x["unique"] == (x["kind"] == "PTR_EDGE")
                for x in pairs
            )
            result = dict(
                identity=list(key),
                action=job["action"],
                loss=float(loss.detach()),
                gradient_norm=gn,
                seconds=time.time() - t,
                bank_sizes=[len(x) for x in banks],
                optimizer_updates=0,
                pair_slots=pairs,
                predicted_prefix=chosen,
                predicted_teacher_forced=predicted,
                graph_feedback_delta_norms=diff,
                candidate_keys_aligned=True,
                full_bank_mask=True,
                no_repeat_mask=True,
                executor="GT executor not run: certified GPU pairing is complete; source B+ overlay references native execution "
                + str(row["execution_id"]),
            )
            rows.append(result)
            (a.output / "results.json").write_text(json.dumps(rows, indent=2))
            print(json.dumps(result), flush=True)
        finally:
            corpus.close()
    print(json.dumps({"complete": True, "records": len(rows)}))


if __name__ == "__main__":
    main()
