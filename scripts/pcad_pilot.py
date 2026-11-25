"""Bounded real-record encode → direct decode → OCC execution evidence."""

import argparse, json, time, traceback
from pathlib import Path
from scripts.mixed500k_asset_reader import read_json
from pcad_extended.normalization import normalize
from cadquery2crs.crs.pruning import prune
from pcad_extended.pruning import remap_bindings
from pcad_extended.build.admission import require_active_results
from pcad_extended.encoder import Encoder
from pcad_extended.grammar import encode
from pcad_extended.runtime import State, execute


def run(row):
    started = time.monotonic()
    step = -1
    result = {
        "record_key": row["record_key"],
        "source": row["source"],
        "actions": row["action_count"],
        "operation_histogram": row["operation_histogram"],
    }
    try:
        source = read_json(row["assets"]["crs"])
        binding = read_json(row["assets"]["native_v2"]["execution_bindings.json"])
        source, pruning = prune(source)
        require_active_results(source)
        binding = remap_bindings(binding, pruning)
        normalized, metadata = normalize(source)
        encoder = Encoder(normalized, metadata, binding)
        state = State(global_transform=metadata["global"])
        actions = []
        evidence = []
        for step, entry in enumerate(source["sequence"]):
            payload, tree = encode(encoder.action(entry["feature"]))
            state, feature = execute(
                payload["value_ids"],
                {e["position"]: e["key"] for e in payload["pointer_targets"]},
                state,
            )
            actions.append(payload)
            evidence.append(
                {
                    "operation": entry["type"],
                    "tokens": len(payload["value_ids"]),
                    "pointers": len(payload["pointer_targets"]),
                    "bodies": len(state.context.bodies),
                }
            )
        terminal, _ = encode(encoder.terminal(), terminal=True)
        state, bodies = execute(terminal["value_ids"], {}, state, terminal=True)
        if set(bodies) != set(pruning["derived_result_bodies"]):
            raise ValueError("executed_final_live_body_mismatch")
        result.update(
            status="retained",
            normalization=metadata,
            pruning=pruning,
            actions_data=actions,
            end=terminal,
            retained_actions=len(actions),
            evidence=evidence,
            result_bodies=bodies,
            executed_crs={
                "schema_version": "0.7-draft",
                "features": state.features,
                "sequence": state.sequence,
                "selections": state.context.selections,
                "result_bodies": [{"body": b} for b in bodies],
            },
        )
    except Exception as exc:
        result.update(
            status="filtered",
            action_index=step,
            reason=str(exc),
            exception=type(exc).__name__,
            traceback=traceback.format_exc(),
        )
    result["seconds"] = time.monotonic() - started
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    results = []
    for index, line in enumerate(a.manifest.read_text().splitlines()):
        row = json.loads(line)
        result = run(row)
        results.append(result)
        (a.output / f"{index:03d}.json").write_text(json.dumps(result, indent=2))
        print(
            json.dumps(
                {
                    k: v
                    for k, v in result.items()
                    if k
                    in ("record_key", "status", "action_index", "reason", "seconds")
                }
            ),
            flush=True,
        )
    report = {
        "records": len(results),
        "retained": sum(r["status"] == "retained" for r in results),
        "operations_executed": sorted(
            {
                e["operation"]
                for r in results
                if r["status"] == "retained"
                for e in r["evidence"]
            }
        ),
        "filtered": [
            dict(record_key=r["record_key"], reason=r["reason"])
            for r in results
            if r["status"] == "filtered"
        ],
    }
    (a.output / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
