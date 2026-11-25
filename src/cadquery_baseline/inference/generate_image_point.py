"""Eight RGB views + trained surface point conditioning, shared generation receipts."""

import argparse
import hashlib
from pathlib import Path

from cadquery_baseline.conditioning import image_point
from cadquery_baseline.data.programs import INSTRUCTION
from cadquery_baseline.inference.generate import (
    Generator,
    positive_int,
    run,
    select_records,
)
from cadquery_baseline.training.train import build


def model_inputs(record):
    # Canonical indexes must already contain the point locator. No GT/provenance
    # joins, mesh reconstruction or ambient supplement are allowed at inference.
    return image_point.input_record(record, {"pointcloud": {}})


class ImagePointGenerator(Generator):
    FORMAT = image_point.FORMAT

    def __init__(self, checkpoint, *, point_weights=None, **kwargs):
        self.point_weights = point_weights
        super().__init__(checkpoint, **kwargs)

    def resolve_config(self, config):
        pc = dict(config["pointcloud"])
        if not pc.get("enabled") or pc.get("kind") != "surface":
            raise ValueError(
                "Expected the trained RGB + surface point-cloud architecture"
            )
        if self.point_weights:
            pc["weights"] = self.point_weights
        weights = Path(pc["weights"]).resolve()
        digest = hashlib.sha256(weights.read_bytes()).hexdigest()
        if digest != pc["weights_sha256"]:
            raise ValueError("Frozen point encoder weights differ from training")
        pc["weights"] = str(weights)
        pc["supplement"] = None
        self.metadata.update(
            input_modalities=["rgb", "pointcloud_surface"],
            resolved_point_weights=str(weights),
            point_weights_sha256=digest,
        )
        return {**config, "pointcloud": pc}

    def build_model(self, config, device):
        # Exactly the training build order: original Qwen/LoRA then point wrapper.
        return image_point.ImagePointModel(build(config, device), config)

    def load_weights(self, saved):
        # Same trainable-name/shape check as the image-point training loader.
        expected = {n: p for n, p in self.model.named_parameters() if p.requires_grad}
        if set(expected) != set(saved["model"]) or any(
            expected[n].shape != v.shape for n, v in saved["model"].items()
        ):
            raise ValueError("adapter configuration mismatch")
        self.model.load_state_dict(saved["model"], strict=False)

    def prepare_inputs(self, record, budget):
        batch, count = image_point.prompt(
            self.processor, model_inputs(record), self.training_config, budget
        )
        return batch, {"point_tokens": count, "pointcloud_present": count > 0}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Final exp3-image-point-ddp-v1 checkpoint",
    )
    ap.add_argument(
        "--model", type=Path, help="Relocated identical Qwen model/processor"
    )
    ap.add_argument(
        "--point-weights",
        type=Path,
        help="Relocated Utonia weights, verified against training SHA256",
    )
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--index", type=Path)
    source.add_argument(
        "--images", type=Path, nargs=8, help="RGB views 0 through 7 in order"
    )
    ap.add_argument(
        "--pointcloud", type=Path, help="Surface NPZ with points_cad_mm for --images"
    )
    ap.add_argument(
        "--sample-key", default="single", help="Must match NPZ sample_key, if present"
    )
    selection = ap.add_mutually_exclusive_group()
    selection.add_argument("--keys-json", type=Path)
    selection.add_argument("--ids", nargs="+")
    ap.add_argument("--max-records", type=positive_int)
    ap.add_argument("--instruction", default=INSTRUCTION)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--max-new-tokens", type=positive_int, default=2048)
    ap.add_argument("--seconds-per-program", type=positive_int, default=120)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    if args.instruction != INSTRUCTION:
        ap.error("Instruction must match the fixed training instruction exactly")
    if args.images:
        if not args.pointcloud or args.keys_json or args.ids or args.max_records:
            ap.error("--images requires --pointcloud and cannot use index selection")
        records = [
            {
                "source": "single",
                "record_key": args.sample_key,
                "variant_id": "000-v000",
                "assets": {
                    "rgb": [
                        {"path": str(p.resolve()), "view_index": i}
                        for i, p in enumerate(args.images)
                    ],
                    "pointcloud_surface": {"path": str(args.pointcloud.resolve())},
                },
            }
        ]
    else:
        if args.pointcloud:
            ap.error("--pointcloud is only for --images; indexes supply point locators")
        records = select_records(
            args.index,
            keys_json=args.keys_json,
            ids=args.ids,
            max_records=args.max_records,
        )
    return run(
        records,
        args.output,
        args.checkpoint,
        model_path=args.model,
        device=args.device,
        max_new_tokens=args.max_new_tokens,
        seconds=args.seconds_per_program,
        index=args.index,
        resume=args.resume,
        generator_type=ImagePointGenerator,
        input_filter=model_inputs,
        generator_options={"point_weights": str(args.point_weights.resolve())}
        if args.point_weights
        else None,
    )


if __name__ == "__main__":
    raise SystemExit(main())
