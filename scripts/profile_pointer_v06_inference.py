#!/usr/bin/env python3
"""One diagnostic checkpoint, bounded cache parity and two one-action requests."""

import argparse
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    log = (args.output / "console.log").open("w", buffering=1)

    class Tee:
        def __init__(self, stream):
            self.stream = stream

        def write(self, value):
            self.stream.write(value)
            log.write(value)
            log.flush()

        def flush(self):
            self.stream.flush()
            log.flush()

    sys.stdout, sys.stderr = Tee(sys.stdout), Tee(sys.stderr)
    import torch
    from scripts.benchmark_pointer_v06_freegen import (
        DEFAULT_CHECKPOINT,
        DEFAULT_CAD_PYTHON,
        DEFAULT_B3,
        SAMPLE_20329,
        _load,
        _run_request,
        _smoke_row,
        _sample_alarm,
    )
    from scripts.check_pointer_v06_cache import check
    from models.crs_pointercad.inference_v06 import ModelPredictorV06

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    model, labels, processor, step, load_times = _load(DEFAULT_CHECKPOINT, device)
    options = SimpleNamespace(
        checkpoint=DEFAULT_CHECKPOINT,
        sample_root=SAMPLE_20329,
        cad_python=DEFAULT_CAD_PYTHON,
        b3_source=DEFAULT_B3,
        max_suffix_atoms=12,
        atol=0.02,
        rtol=0.02,
        decoder_numerics="checkpoint",
        max_actions=1,
        max_atoms_per_action=64,
        max_qwen_tokens=4096,
        sample_timeout_seconds=120.0,
        diagnose_sketch=False,
    )
    # These local wrappers time only existing operations; no production timing
    # overhead, host scalar reads or per-token CUDA synchronizations are added.
    timings, events = {}, []

    def wrap(obj, name, label, cuda=False):
        original = getattr(obj, name)

        def wrapped(*a, **kw):
            started = time.perf_counter()
            if cuda:
                begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                begin.record()
            try:
                return original(*a, **kw)
            finally:
                timings[label] = timings.get(label, 0.0) + time.perf_counter() - started
                if cuda:
                    end.record()
                    events.append((label, begin, end))

        setattr(obj, name, wrapped)

    def collect():
        torch.cuda.synchronize(device)
        result = dict(timings)
        for label, begin, end in events:
            name = label.replace("_host_s", "_stream_span_s")
            result[name] = result.get(name, 0.0) + begin.elapsed_time(end) / 1000
        return result

    wrap(model, "candidate_view", "candidate_bank_host_s", cuda=True)
    wrap(model.query_heads, "score", "pointer_score_host_s", cuda=True)
    wrap(
        ModelPredictorV06,
        "numeric_atom",
        "numeric_prediction_and_feedback_inclusive_host_s",
    )
    wrap(ModelPredictorV06, "_append_atom", "atom_serialization_host_s")
    with _sample_alarm(180):
        parity = check(model, processor, labels, options, device)
    parity["local_timings"] = collect()
    (args.output / "cache-parity.json").write_text(json.dumps(parity, indent=2))
    results = []
    row = _smoke_row(SAMPLE_20329, 2)
    for cache, grammar in [("off", "reference"), ("action", "cached")]:
        timings.clear()
        events.clear()
        options.qwen_cache, options.grammar_runtime = cache, grammar
        record = _run_request(
            mode="continue_from_state",
            row=row,
            images=[Path(p) for p in row["images"]],
            output=args.output / cache,
            model=model,
            processor=processor,
            labels=labels,
            args=options,
            device=device,
            checkpoint_step=step,
            materialization_seconds=0.0,
            first_result=False,
        )
        record["local_host_timings"] = collect()
        results.append(record)
        print(
            json.dumps(
                {
                    k: record[k]
                    for k in (
                        "qwen_cache",
                        "warm_generation_seconds",
                        "generated_atom_count",
                        "committed_new_actions",
                        "failure_code",
                    )
                }
            ),
            flush=True,
        )
    parity_passed = all(
        parity[k]
        for k in (
            "all_input_contracts_equal",
            "all_outputs_within_tolerance",
            "grammar_top1_agreement",
            "pointer_scores_within_tolerance",
            "pointer_top1_agreement",
        )
    )
    (args.output / "results.json").write_text(
        json.dumps(
            dict(
                checkpoint=str(DEFAULT_CHECKPOINT),
                cache_parity_passed=parity_passed,
                global_step=step,
                load_times=load_times,
                requests=results,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
