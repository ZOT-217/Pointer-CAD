"""Metadata-only inventory plus deterministic 16/source CQ inspection; small pilot inputs."""

import argparse
import ast
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from cadquery_baseline.data.programs import (
    backbone,
    digest,
    key,
    normalize,
    read_bytes,
    write_json,
    write_jsonl,
    MODEL,
)
from cadquery_baseline.data.record_reader import iter_records


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--release", default="/mnt/afs/L202500475/outputs/data/releases/mixed500k-v3"
    )
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--model", default=MODEL)
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    processor = backbone.load_processor(args.model)
    summaries = {}
    cohorts = {}
    for split, expected in [("train", 41285), ("val", 768), ("test", 1536)]:
        index = Path(args.release) / "indexes" / f"{split}_records.jsonl"
        counts = Counter()
        operations = defaultdict(Counter)
        selected = defaultdict(list)
        manifest = []
        for row in iter_records(index):
            source = row["source"]
            counts[source] += 1
            operations[source][row["action_count"]] += 1
            # Bounded deterministic hash sample, independent of index order.
            rank = digest(("exp3-20261103:" + repr(key(row))).encode())
            selected[source].append((rank, row))
            selected[source].sort(key=lambda x: x[0])
            del selected[source][16:]
            manifest.append(
                {
                    k: row[k]
                    for k in (
                        "source",
                        "record_key",
                        "variant_id",
                        "split",
                        "action_count",
                        "group_key",
                        "lineage_key",
                    )
                }
            )
        assert sum(counts.values()) == expected, (split, counts)
        assert len({key(r) for r in manifest}) == expected
        write_jsonl(args.output / f"{split}_membership.jsonl", manifest)
        summaries[split] = {
            "index": str(index),
            "index_sha256": digest(index.read_bytes()),
            "records": sum(counts.values()),
            "sources": dict(counts),
            "action_count_histogram": dict(operations),
            "source_balanced_probability_per_record": {
                s: 1 / (len(counts) * n) for s, n in counts.items()
            },
            "expected_source_probability": {s: 1 / len(counts) for s in counts},
        }
        cohorts[split] = [r for s in sorted(selected) for _, r in selected[s]]
        write_jsonl(args.output / f"pilot_{split}.jsonl", cohorts[split])
        print(split, dict(counts), flush=True)
    # Inspect 16 per source on Train; independent Val and Test memberships preserved.
    inspections = []
    for i, row in enumerate(cohorts["train"]):
        raw = read_bytes(row["assets"]["cadquery"])
        code = normalize(raw)
        path = args.output / "inspected_programs" / f"{i:02d}-{row['source']}.py"
        path.parent.mkdir(exist_ok=True)
        path.write_text(code)
        try:
            tree = ast.parse(code)
            imports = [
                ast.unparse(n)
                for n in ast.walk(tree)
                if isinstance(n, (ast.Import, ast.ImportFrom))
            ]
            calls = Counter(
                ast.unparse(n.func) for n in ast.walk(tree) if isinstance(n, ast.Call)
            )
            names = [
                ast.unparse(n.targets[0])
                for n in tree.body
                if isinstance(n, ast.Assign)
            ]
            syntax = True
            error = None
        except SyntaxError as e:
            imports = []
            calls = {}
            names = []
            syntax = False
            error = str(e)
        entry = {
            "key": key(row),
            "source": row["source"],
            "action_count": row["action_count"],
            "raw_sha256": digest(raw),
            "normalized_sha256": digest(code.encode()),
            "program_tokens": len(
                processor.tokenizer.encode(code, add_special_tokens=False)
            ),
            "lines": len(code.splitlines()),
            "syntax_ok": syntax,
            "error": error,
            "imports": imports,
            "top_level_assignment_names": names,
            "calls": dict(calls),
            "file": str(path),
        }
        inspections.append(entry)
        print(
            "inspected", i, row["source"], entry["program_tokens"], imports, flush=True
        )
    write_json(args.output / "source_inspection.json", inspections)
    write_json(args.output / "source_statistics.json", summaries)
    write_json(
        args.output / "preparation.json",
        {
            "release": args.release,
            "published": (Path(args.release) / "complete.json").exists(),
            "normalization": "UTF-8 BOM removal, CRLF/CR to LF, one final newline only; no code rewriting",
            "inspection": "16 hash-selected Train records per source",
            "pilot": "48 Train; 48 independent Val candidates; 48 Test candidates unused for pilot tuning",
        },
    )


if __name__ == "__main__":
    main()
