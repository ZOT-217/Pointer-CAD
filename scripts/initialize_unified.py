"""Deterministic fresh step zero; never imports an older task checkpoint."""

import argparse, hashlib, json, subprocess, sys
from pathlib import Path
import torch
from models.crs_pointercad.unified import create_model
from models.crs_pointercad.backbone_qwen35 import checkpoint_payload


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=Path("config/unified/primary.json"))
    p.add_argument(
        "--cohort",
        type=Path,
        default=Path(
            "/mnt/afs/L202500475/experiment/legacy-outputs/sketch-numeric-20261102/cohort.json"
        ),
    )
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    if (a.output / "step0.pt").exists():
        raise ValueError("immutable initialization already exists")
    config = json.loads(a.config.read_text())
    cohort = json.loads(a.cohort.read_text())
    assert not {tuple(r["identity"]) for r in cohort["train"]} & {
        tuple(r["identity"]) for r in cohort["heldout"]
    }
    slots = [s for r in cohort["train"] for s in r["numeric"]]
    # All training values, no held-out statistic or model output.
    labels = cohort["train"][0]["grammar_vocabulary"]
    grammar = {x: i for i, x in enumerate(labels)}
    model, processor = create_model(
        config,
        grammar,
        torch.device(a.device),
        calibration=([s["value"] for s in slots], [s["numeric_role"] for s in slots]),
    )
    receipt = json.loads(
        (Path(model.configured_base_model) / "DOWNLOAD_RECEIPT.json").read_text()
    )
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    meta = dict(
        code_commit=commit,
        model_revision=receipt,
        tokenizer_revision=receipt["revision"],
        initialization_seed=config["initialization_seed"],
        numeric_anchor_token_id=model.numeric_anchor_token_id,
        calibration=dict(
            source=str(a.cohort),
            sha256=hashlib.sha256(a.cohort.read_bytes()).hexdigest(),
            split="train",
            records=len(cohort["train"]),
            values=len(slots),
            gain=float(model.numeric_encoder.residual_gain),
            anchor_norm=float(model.numeric_encoder.anchor.norm()),
        ),
        initialization_id="pre500k-"
        + hashlib.sha256(
            json.dumps(
                dict(
                    config=config,
                    commit=commit,
                    cohort=hashlib.sha256(a.cohort.read_bytes()).hexdigest(),
                ),
                sort_keys=True,
            ).encode()
        ).hexdigest()[:24],
    )
    model.initialization_metadata = meta
    torch.save(checkpoint_payload(model, labels, global_step=0), a.output / "step0.pt")
    meta.update(
        config=config,
        grammar_labels=labels,
        optimizer="absent; fresh optimizer required",
        pretrained_weights="reference only; excluded from state",
    )
    (a.output / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
