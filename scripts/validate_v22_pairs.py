"""Four existing paired fixtures, trained joint weights, explicit topology evidence."""

import argparse, json, time
from pathlib import Path
import torch
from scripts.infer_pointer_v06 import load_model
from models.crs_pointercad.backbone_qwen35 import load_processor
from scripts.probe_pointer_pre500k import Study
from scripts.probe_v22_learning import gradient_groups
from scripts.train_pointer_v05_scaleup import uvnet_bn_batch_stats
from models.crs_pointercad.training_v05 import _training_action_loss_certified
from models.crs_pointercad.native_v05 import V06
from models.crs_pointercad.selection import teacher_masks, SelectionState


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--cohort", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    m, labels, step = load_model(a.checkpoint, torch.device("cuda:0"))
    m.language_model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    m.native_activation_checkpoint = True
    assert m.pointer_topology and m.sketch_version == "sketch-v2.2"
    study = Study(
        a,
        m,
        load_processor(m.configured_base_model),
        {s: i for i, s in enumerate(labels)},
    )
    results = []
    try:
        for row in study.manifest["paired"]:
            it = study.item(row)
            kw = study.kwargs(it)
            m.train()
            m.zero_grad(set_to_none=True)
            out = m.forward_ragged(**kw)
            loss, met = _training_action_loss_certified(
                m,
                *it[:5],
                expected_version=V06,
                visual_features=it[5],
                forward_output=out,
                collect_metrics=False,
            )
            assert torch.isfinite(loss)
            loss.backward()
            grads = gradient_groups(m)
            m.zero_grad(set_to_none=True)
            del out
            m.eval()
            with torch.no_grad(), uvnet_bn_batch_stats(m, True):
                out = m.forward_ragged(**kw)
                specs = out.pointer_specs_by_example[0]
                banks = out.candidate_banks_by_example[0]
                valid, pos, _ = teacher_masks(
                    specs, banks, no_repeat=True, breps=[it[4]], topology=True
                )
                assert all(bool(v[s["target_index"]]) for v, s in zip(valid, specs))
                choices, logits = m.inference_pointer_decode(
                    kw["input_ids"],
                    kw["attention_mask"],
                    it[3],
                    [s["position"] for s in specs],
                    [s["pointer_type"] for s in specs],
                    breps=[it[4]],
                    feedback_positions=[s["feedback_position"] for s in specs],
                    selection_roles=[s["selection_role"] for s in specs],
                    use_cache=True,
                    return_logits=True,
                    image_grid_thw=kw["image_grid_thw"],
                    visual_token_positions=kw["visual_token_positions"][0],
                    context_position=kw["context_positions"][0],
                    visual_features=it[5],
                    eligibility_mode="off",
                    numeric_feedback=kw.get("numeric_feedback", [[]])[0],
                )
            predstate = SelectionState.with_topology([it[4]])
            pairs = []
            chosen = []
            feedback = []
            for s, b, c, x in zip(specs, banks, choices, logits):
                role = s["selection_role"]
                mask = predstate.valid_mask(b, role)
                assert mask[c[1]] and torch.equal(mask.cpu(), torch.isfinite(x).cpu())
                predstate.observe(b, role, c[1], enforce=True)
                key = c[2]
                chosen.append(
                    dict(
                        kind=role.kind,
                        target_index=c[1],
                        target_candidate=dict(
                            kind=key.kind, owner=key.owner, local_index=key.local_index
                        ),
                    )
                )
                m.gnn_feedback_mode = "graph_enriched"
                enriched = m.feedback_for(s["pointer_type"], b, s["target_index"])
                m.gnn_feedback_mode = "raw"
                raw = m.feedback_for(s["pointer_type"], b, s["target_index"])
                m.gnn_feedback_mode = "graph_enriched"
                feedback.append(float((enriched - raw).norm()))
            for i in range(0, len(specs), 2):
                e, f = [
                    banks[j].index_to_external(specs[j]["target_index"])
                    for j in (i, i + 1)
                ]
                pe, pf = [choices[j][2] for j in (i, i + 1)]
                inc = predstate.topology.get(e)
                pinc = predstate.topology.get(pe)
                pairs.append(
                    dict(
                        unit=specs[i]["selection_role"].unit_id,
                        gt_edge=str(e),
                        gt_face=str(f),
                        gt_incident=f in inc if inc else None,
                        gt_fallback=not bool(inc),
                        gt_eligible=bool(valid[i + 1][specs[i + 1]["target_index"]]),
                        predicted_edge=str(pe),
                        predicted_face=str(pf),
                        predicted_incident=pf in pinc if pinc else None,
                        predicted_fallback=not bool(pinc),
                        predicted_eligible=pf in pinc if pinc else pf.owner == pe.owner,
                        exact_pair=pe == e and pf == f,
                        edge_exact=pe == e,
                        face_exact=pf == f,
                        eligible_faces=int(torch.isfinite(logits[i + 1]).sum()),
                        graph_face_row=it[4].face_keys.index(f),
                    )
                )
            result = dict(
                **row,
                checkpoint=str(a.checkpoint),
                checkpoint_updates=step,
                optimizer_updates=0,
                loss=float(loss.detach()),
                gradients=grads,
                pairs=pairs,
                predicted_prefix=chosen,
                teacher_target_eligible=True,
                graph_feedback_delta_norms=feedback,
                GT_FACE_reuses=len(pairs) - len({p["gt_face"] for p in pairs}),
                predicted_FACE_reuses=len(pairs)
                - len({p["predicted_face"] for p in pairs}),
            )
            results.append(result)
            (a.output / "results.json").write_text(json.dumps(results, indent=2))
            print(json.dumps(result), flush=True)
    finally:
        study.close()


if __name__ == "__main__":
    main()
