"""Small real-input checks for masking, unchanged targets and bounded execution."""

import json
from pathlib import Path
import tempfile
from .data import backbone, encode, prompt, read_program, key, write_json, MODEL
from .record_reader import iter_records
from .evaluate import run_worker


def main():
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    processor = backbone().load_processor(MODEL)
    rows = list(iter_records(args.data / "pilot_train.jsonl"))
    checks = []
    for source in sorted({r["source"] for r in rows}):
        r = next(r for r in rows if r["source"] == source)
        batch, stats = encode(processor, r, 8192)
        n = stats["prompt_tokens"]
        assert (batch["labels"][0, :n] == -100).all()
        target = processor.tokenizer.decode(
            batch["labels"][0, n:], skip_special_tokens=False
        )
        assert target == read_program(r) + "<|im_end|>"
        assert batch["image_grid_thw"].shape[0] == 8
        try:
            encode(processor, r, stats["total_tokens"] - 1)
        except ValueError as e:
            assert "OUT_OF_CONTEXT" in str(e)
        else:
            raise AssertionError("target silently truncated")
        minimal = {k: r[k] for k in ("source", "record_key", "variant_id")}
        minimal["assets"] = {"rgb": r["assets"]["rgb"]}
        without_gt = prompt(processor, minimal)
        assert (without_gt["input_ids"] == batch["input_ids"][:, :n]).all()
        code = args.output / f"{source}.py"
        code.write_text(read_program(r))
        execution = run_worker(["--program", str(code)], args.output / source)
        checks.append(
            {
                "source": source,
                "key": key(r),
                "input": stats,
                "mask_and_no_gt_inference": "pass",
                "source_execution": execution,
            }
        )
    invalid = args.output / "invalid.py"
    invalid.write_text("result = (\n")
    result = run_worker(["--program", str(invalid)], args.output / "invalid")
    assert not result["executed"]
    invalid_result = result
    loop = args.output / "loop.py"
    loop.write_text("while True: pass\n")
    timeout = run_worker(["--program", str(loop)], args.output / "timeout", timeout=3)
    assert timeout.get("status") == "timeout"
    # Analytic geometry identity verifies the score path independently of dataset reconstruction.
    box = args.output / "box.py"
    box.write_text('import cadquery as cq\nresult = cq.Workplane("XY").box(2,3,4)\n')
    result = run_worker(["--program", str(box)], args.output / "box")
    assert result["valid_brep"], result
    score = run_worker(
        [
            "--pred-step",
            str(args.output / "box/result.step"),
            "--reference-step",
            str(args.output / "box/result.step"),
        ],
        args.output / "identity",
    )
    assert abs(score["iou"] - 1) < 1e-8, score
    assert score["chamfer_squared_normalized"] < 0.001, score
    write_json(
        args.output / "checks.json",
        {
            "real_inputs": checks,
            "invalid_program": invalid_result,
            "timeout": timeout,
            "identity_geometry": score,
            "status": "pass",
        },
    )
    print(json.dumps(checks, indent=2))


if __name__ == "__main__":
    main()
