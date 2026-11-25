"""Image-only single/batch inference through the verified Qwen3.5 generation path."""

import argparse
from collections import Counter
import json
from pathlib import Path
import time

import torch
from transformers import StoppingCriteria, StoppingCriteriaList

from cadquery_baseline.data.programs import (
    INSTRUCTION,
    backbone,
    key,
    prompt,
    write_json,
)
from cadquery_baseline.data.record_reader import iter_records
from cadquery_baseline.training.train import FORMAT, build, load_adapter


class GenerationDeadline(StoppingCriteria):
    """Soft wall deadline, checked after each decoding step (including prefill)."""

    def __init__(self, seconds):
        self.deadline = time.monotonic() + seconds
        self.reached = False

    def __call__(self, input_ids, scores, **kwargs):
        self.reached = time.monotonic() >= self.deadline
        return torch.full(
            (input_ids.shape[0],),
            self.reached,
            dtype=torch.bool,
            device=input_ids.device,
        )


def stop_reason(ids, eos, budget, timed_out):
    # EOS wins even when it arrives on the last allowed decoding step.
    if ids and ids[-1] == eos:
        return "eos"
    if len(ids) >= budget:
        return "token_limit"
    if timed_out:
        return "time_limit"
    return "unknown_stop"


def select_records(index, *, keys_json=None, ids=None, max_records=None):
    wanted = None
    if keys_json:
        values = json.loads(Path(keys_json).read_text())
        if not isinstance(values, list) or any(
            not isinstance(k, list)
            or len(k) != 3
            or any(not isinstance(v, str) for v in k)
            for k in values
        ):
            raise ValueError(
                "keys JSON must be a list of [source, record_key, variant_id]"
            )
        wanted = {tuple(k) for k in values}
        if len(wanted) != len(values):
            raise ValueError("Duplicate selected key")
    requested_ids = set(ids or [])
    records, seen, found_ids = [], set(), set()
    for record in iter_records(index):
        k = key(record)
        if k in seen:
            raise ValueError(f"Duplicate canonical record: {k}")
        seen.add(k)
        if wanted is not None and k not in wanted:
            continue
        if requested_ids and record["record_key"] not in requested_ids:
            continue
        records.append(record)
        found_ids.add(record["record_key"])
    if wanted is not None and wanted - {key(r) for r in records}:
        raise ValueError("Selected keys absent from index")
    if requested_ids - found_ids:
        raise ValueError("Selected IDs absent from index")
    if max_records is not None:
        records = records[:max_records]
    if not records:
        raise ValueError("No records selected")
    return records


def image_only(record):
    # No original record or supervision is passed to the processor/model.
    return {
        "source": record["source"],
        "record_key": record["record_key"],
        "variant_id": record["variant_id"],
        "assets": {"rgb": record["assets"]["rgb"]},
    }


class Generator:
    FORMAT = FORMAT

    def __init__(self, checkpoint, *, model_path=None, device="cuda"):
        saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
        config = dict(saved["config"])
        if saved.get("format") != self.FORMAT or saved.get("step") != config["updates"]:
            raise ValueError(
                "Expected a completed DDP run; pilot/partial checkpoint rejected"
            )
        self.metadata = {
            "checkpoint": str(Path(checkpoint).resolve()),
            "checkpoint_format": saved["format"],
            "checkpoint_step": saved["step"],
            "training_config": config.copy(),
            "index_sha256": saved["index_sha256"],
        }
        if model_path:
            config["model"] = str(model_path)
        self.metadata["resolved_model"] = config["model"]
        self.training_config = config
        self.device, self.max_length = device, config["max_length"]
        self.model = build(config, device)
        load_adapter(self.model, saved)
        self.model.eval()
        self.model.model.language_model.gradient_checkpointing_disable()
        self.model.config.use_cache = True
        self.processor = backbone.load_processor(config["model"])
        self.eos = self.processor.tokenizer.convert_tokens_to_ids("<|im_end|>")
        if self.processor.tokenizer.encode("<|im_end|>", add_special_tokens=False) != [
            self.eos
        ]:
            raise ValueError("Training target ending must be a single im_end token")
        self.metadata.update(
            eos_token_id=self.eos,
            instruction=INSTRUCTION,
            target_ending="<|im_end|>",
            decoding="greedy",
            trainable_parameters=sum(
                p.numel() for p in self.model.parameters() if p.requires_grad
            ),
        )

    def prepare_inputs(self, record, budget):
        return prompt(self.processor, image_only(record)), {}

    def generate(self, rgb_record, max_new_tokens, seconds):
        batch, extra_stats = self.prepare_inputs(rgb_record, max_new_tokens)
        n = batch["input_ids"].shape[1]
        stats = {
            "prompt_tokens": n,
            "rgb_views": int(batch["image_grid_thw"].shape[0]),
            "generation_budget": max_new_tokens,
            **extra_stats,
        }
        if n + max_new_tokens > self.max_length:
            return "", {
                **stats,
                "status": "out_of_context",
                "completed": False,
                "stop_reason": "out_of_context",
                "generated_tokens": 0,
                "token_ids": [],
            }
        inputs = {k: v.to(self.device) for k, v in batch.items()}
        timer = GenerationDeadline(seconds)
        with torch.inference_mode():
            generated = self.model.generate(
                **inputs,
                do_sample=False,
                num_beams=1,
                max_new_tokens=max_new_tokens,
                stopping_criteria=StoppingCriteriaList([timer]),
                eos_token_id=self.eos,
                pad_token_id=self.processor.tokenizer.pad_token_id,
                use_cache=True,
                past_key_values=backbone.new_hybrid_cache(self.model),
            )
        ids = generated[0, n:].tolist()
        reason = stop_reason(ids, self.eos, max_new_tokens, timer.reached)
        # Identical baseline decoding; no program repairs, fence stripping or result synthesis.
        code = self.processor.tokenizer.decode(ids, skip_special_tokens=True)
        return code, {
            **stats,
            "status": "generated",
            "completed": reason == "eos",
            "generated_tokens": len(ids),
            "token_ids": ids,
            "stop_reason": reason,
            "time_limit_reached": timer.reached,
            "token_limit_reached": len(ids) >= max_new_tokens,
        }


def run(
    records,
    output,
    checkpoint,
    *,
    model_path=None,
    device="cuda",
    max_new_tokens=2048,
    seconds=120,
    index=None,
    generator_type=Generator,
    input_filter=image_only,
):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError(
            "Output directory must be empty; use a new directory for each run"
        )
    write_json(output / "selected_keys.json", [key(r) for r in records])
    # Persist only the model inputs, separately from the evaluator's canonical index.
    with (output / "inputs.jsonl").open("w") as stream:
        for record in records:
            stream.write(json.dumps(input_filter(record)) + "\n")
    metadata = {
        "checkpoint": str(Path(checkpoint).resolve()),
        "index": str(index) if index else None,
        "max_new_tokens": max_new_tokens,
        "seconds_per_program": seconds,
        "time_limit_policy": "soft deadline checked after each decoding step",
        "gt_inputs_used": False,
        "selected_records": len(records),
    }
    load_error = None
    try:
        generator = generator_type(checkpoint, model_path=model_path, device=device)
        metadata.update(generator.metadata)
    except Exception as exc:
        load_error = repr(exc)
        metadata["model_load_error"] = load_error
    write_json(output / "run.json", metadata)
    rows = []
    with (output / "generations.jsonl").open("w") as stream:
        for i, record in enumerate(records):
            start = time.monotonic()
            path = output / f"{i:06d}.py"
            entry = {
                "key": key(record),
                "source": record["source"],
                "completed": False,
                "program_path": str(path),
                "generated_tokens": 0,
                "token_ids": [],
            }
            code = ""
            if load_error:
                entry.update(
                    status="model_load_error", stop_reason="error", error=load_error
                )
            else:
                try:
                    code, result = generator.generate(
                        input_filter(record), max_new_tokens, seconds
                    )
                    entry.update(result)
                except Exception as exc:
                    entry.update(
                        status="generation_error", stop_reason="error", error=repr(exc)
                    )
            path.write_text(code)
            entry["seconds"] = time.monotonic() - start
            rows.append(entry)
            stream.write(json.dumps(entry) + "\n")
            stream.flush()
            print(
                json.dumps({k: v for k, v in entry.items() if k != "token_ids"}),
                flush=True,
            )
            n = len(rows)
            summary = {
                **metadata,
                "records": n,
                "completed": sum(r["completed"] for r in rows),
                "completion_rate": sum(r["completed"] for r in rows) / n,
                "generated_tokens": sum(r["generated_tokens"] for r in rows),
                "seconds": sum(r["seconds"] for r in rows),
                "status_counts": dict(Counter(r["status"] for r in rows)),
                "stop_reason_counts": dict(Counter(r["stop_reason"] for r in rows)),
                "all_records_attempted": n == len(records),
            }
            write_json(output / "summary.json", summary)
    return 1 if load_error or any(r["status"] != "generated" for r in rows) else 0


def positive_int(value):
    n = int(value)
    if n <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return n


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument(
        "--model", type=Path, help="Relocated copy of the same base model and processor"
    )
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--index", type=Path, help="Canonical Val/Test index")
    source.add_argument(
        "--images",
        nargs=8,
        type=Path,
        metavar="RGB",
        help="Views 0 through 7, in order",
    )
    selection = ap.add_mutually_exclusive_group()
    selection.add_argument(
        "--keys-json", type=Path, help="JSON list of [source, record_key, variant_id]"
    )
    selection.add_argument(
        "--ids", nargs="+", help="Selected canonical record_key values"
    )
    ap.add_argument("--max-records", type=positive_int)
    ap.add_argument(
        "--instruction",
        default=INSTRUCTION,
        help="Must equal the fixed training instruction",
    )
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--max-new-tokens", type=positive_int, default=2048)
    ap.add_argument("--seconds-per-program", type=positive_int, default=120)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    if args.instruction != INSTRUCTION:
        ap.error("Instruction must match the fixed training instruction exactly")
    if args.images:
        if args.keys_json or args.ids or args.max_records:
            ap.error("Record selection requires --index")
        records = [
            {
                "source": "single",
                "record_key": "single",
                "variant_id": "000-v000",
                "assets": {
                    "rgb": [
                        {"path": str(p.resolve()), "view_index": i}
                        for i, p in enumerate(args.images)
                    ]
                },
            }
        ]
    else:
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
    )


if __name__ == "__main__":
    raise SystemExit(main())
