"""Optional CPU full-release program-token inventory; never truncates or filters targets.
No images/Native assets are materialized. Actual multimodal lengths are checked by trainer.
"""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from cadquery_baseline.data.programs import (
    backbone,
    key,
    read_program,
    write_json,
    MODEL,
)
from cadquery_baseline.data.record_reader import iter_records


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--model", default=MODEL)
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    tok = backbone.load_processor(args.model).tokenizer
    groups = defaultdict(list)
    errors = 0
    with (args.output / "program_lengths.jsonl").open("w") as f:
        for r in iter_records(args.index):
            row = {
                "key": key(r),
                "source": r["source"],
                "action_count": r["action_count"],
            }
            try:
                code = read_program(r)
                n = len(tok.encode(code, add_special_tokens=False)) + 1
                row.update(
                    {"program_tokens_including_eos": n, "lines": len(code.splitlines())}
                )
                groups[r["source"]].append(n)
            except Exception as e:
                row["input_error"] = repr(e)
                errors += 1
            f.write(json.dumps(row) + "\n")
            f.flush()
    stats = {}
    for s, values in groups.items():
        values.sort()
        stats[s] = {
            "records": len(values),
            "tokens": sum(values),
            "min": values[0],
            "max": values[-1],
            "p50": values[len(values) // 2],
            "p95": values[int(len(values) * 0.95)],
            "p99": values[int(len(values) * 0.99)],
        }
    write_json(
        args.output / "summary.json",
        {
            "by_source": stats,
            "input_errors": errors,
            "note": "Program lengths only. Image prompt length is added by trainer without truncation.",
        },
    )


if __name__ == "__main__":
    main()
