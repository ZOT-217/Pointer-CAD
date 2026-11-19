"""Actual N1/T1 cached decoder, matched full-prefix numeric reference."""

import argparse, json
from pathlib import Path
import torch
from scripts.infer_pointer_v06 import load_model
from models.crs_pointercad.backbone_qwen35 import load_processor
from models.crs_pointercad.native_v06 import (
    load_v06_selection,
    CertifiedPointerV06Corpus,
)
from models.crs_pointercad.sequence import Stage2QwenCollator
from models.crs_pointercad.inference_v06 import ModelPredictorV06, CadWorkerClient
from scripts.train_pointer_v05_scaleup import uvnet_bn_batch_stats


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    model, labels, step = load_model(a.checkpoint, torch.device("cuda:0"))
    processor = load_processor(model.configured_base_model)
    model.language_model.gradient_checkpointing_disable()
    selection = load_v06_selection(
        "/mnt/afs/L202500475/experiment/pointer-v06-b4-train2k-20261021/data-smoke/selection.json"
    )
    corpus = CertifiedPointerV06Corpus(selection, split="train")
    key = next(k for k in corpus.records if k[1] == "sample-20329")
    seq = corpus.collate_record(
        key,
        Stage2QwenCollator(
            processor, grammar_vocabulary={x: i for i, x in enumerate(labels)}
        ),
    )
    state, brep = corpus.state_for(key, 2)
    with torch.no_grad(), uvnet_bn_batch_stats(model, True):
        native = model._native_maps((state,), [brep])[0]
        grid = seq.image_grid_thw.to("cuda")
        features = model.encode_visual(seq.pixel_values, grid)
        prefix = seq.input_ids[: seq.conditioning_end].unsqueeze(0).to("cuda")
        emb, _ = model._prepare_embeddings(
            prefix,
            state,
            attention_mask=torch.ones_like(prefix),
            native_maps=native,
            image_grid_thw=grid,
            visual_features=features,
            context_position=seq.context_position,
        )
        predictors = [
            ModelPredictorV06(model, processor, labels, use_cache=c)
            for c in (False, True)
        ]
        for pred in predictors:
            pred.prefix_ids = prefix[0].tolist()
            pred.image_grid = grid
            pred.prefix_embeddings = emb
            pred.state = state
            pred.native_maps = native
            pred.banks = {}
        checks = []
        for atom in ("<ss>", "BODY", "FACE", "<face_ptr>"):
            for pred in predictors:
                pred._append_atom(atom)
        selected = [pred.pointer("FACE", "support") for pred in predictors]
        # Match actual selected entity to isolate numeric cache precision.
        predictors[1].feedback_events = list(predictors[0].feedback_events)
        for i in range(4):
            for pred in predictors:
                pred._append_atom("<lv>")
            hidden = [pred._hidden().float() for pred in predictors]
            values = [
                pred.numeric_atom("LENGTH", numeric_role="length")
                for pred in predictors
            ]
            checks.append(
                dict(
                    site=i,
                    full_si=float(values[0]),
                    cached_si=float(values[1]),
                    difference_mm=abs(float(values[0]) - float(values[1])) * 1000,
                    hidden_relative_l2=float(
                        (hidden[0] - hidden[1]).norm() / hidden[0].norm()
                    ),
                    slots=[len(p.action_embeddings) for p in predictors],
                )
            )
            ref, cached = predictors
            cached.action_ids = list(ref.action_ids)
            cached.action_embeddings = list(ref.action_embeddings)
            cached.action_atoms = list(ref.action_atoms)
        row = next(r for r in selection["records"] if tuple(r["identity"]) == key)
        sample = Path(row["image_manifest"]).parents[2]
        crs = sample / "variants/000-v000/representations/crs.json"
        pred = ModelPredictorV06(model, processor, labels, use_cache=True)
        pred.prepare([sample / f"modalities/images/view_{i:02d}.png" for i in range(8)])
        with CadWorkerClient(
            cad_python="/root/miniconda/envs/cadquery2crs/bin/python",
            b3_source="/mnt/afs/L202500475/outputs/data/legacy/worktree-artifacts/cadquery2crs-b3-v06-crs-byte-identity-20261021",
            grammar_runtime="sketch-v2",
        ) as worker:
            worker.request("init", prefix_crs=str(crs), prefix_actions=2)
            response = worker.request("begin_action")
            pred.start_action(response["snapshot"], response["summary"])
            grammar = iter(
                ("<st>", "<body_ptr>", "TranslateTransform", "<vec>", "<es>")
            )
            atoms = []
            for _ in range(20):
                d = response["decision"]
                if d["category"] == "grammar":
                    atom = next(grammar)
                    assert atom in d["choices"]
                    atom = pred.grammar_atom((atom,))
                elif d["category"] == "numeric":
                    atom = pred.numeric_atom(
                        d["numeric_kind"], numeric_role=d.get("numeric_role")
                    )
                else:
                    raise ValueError(d)
                atoms.append(atom)
                response = worker.request("advance", atom=atom)
                pending = response.get("decision")
                if pending and pending["category"] == "pointer":
                    chosen = pred.pointer(pending["kind"], pending["role"])
                    response = worker.request("bind", kind=pending["kind"], **chosen)
                    pred.forced_atoms(
                        response["forced_atoms"],
                        numeric_slots=response.get("forced_numeric_slots", []),
                    )
                if atom == "<es>":
                    committed = worker.request("commit")
                    export = worker.request(
                        "export", output_dir=str(a.output / "translation"), partial=True
                    )
                    break
            else:
                raise ValueError("translation did not terminate")
    report = dict(
        step=step,
        numeric_reference="full_prefix; matched physical feedback; BF16 equivalence not claimed",
        numeric_cache=checks,
        selected=selected,
        live_translation=dict(
            atoms=atoms,
            commit=committed,
            export=export,
            scope="prescribed grammar; model BODY/VECTOR3 and N1 feedback",
        ),
        decisions=pred.decisions,
    )
    (a.output / "decode.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(dict(numeric_cache=checks, translation=True, step=step)))
    corpus.close()


if __name__ == "__main__":
    main()
