"""Replay an exact CRS document and capture supervision inputs per step."""

import time
from cadquery2crs.crs.reconstruction import reconstruct_v07_document
from pcad_extended.representation.normalization import global_transform
from pcad_extended.execution.state import State
from pcad_extended.build.bindings import execution_bindings
from pcad_extended.build.snapshots import dump, write_snapshot


def replay_source_prefixes(document, source, destination):
    """Run original CRS and capture Native and selection bindings as it executes."""
    normalization = {"global": global_transform(source)}
    dump(destination / "normalization.json", normalization)
    native = destination / "native"
    native.mkdir()
    blocks = {}
    bindings = []
    binding_errors = []
    sampled = 0
    max_bank = 0
    native_started = time.monotonic()

    def capture(step, _entry, context, active, graph):
        nonlocal sampled, max_bank
        state = State(
            context=context,
            active_bodies=active,
            body_graph=graph,
            sequence=tuple(source["sequence"][:step]),
        )
        count, size = write_snapshot(state, source, normalization, native, blocks)
        sampled += count
        max_bank = max(max_bank, size)
        if step < len(source["sequence"]):
            fid = source["sequence"][step]["feature"]
            try:
                bindings.extend(execution_bindings(source["features"][fid], fid, state))
            except OSError:
                raise
            except Exception as exc:
                binding_errors.append(
                    dict(step=step, reason=f"{type(exc).__name__}:{exc}")
                )

    result = reconstruct_v07_document(document, validate=False, _on_step=capture)
    if not result.success:
        dump(
            destination / "reconstruction.json",
            dict(
                success=False,
                failure_kind=result.failure_kind,
                feature=result.feature_id,
                error=result.error,
                checkpoints=result.checkpoints,
            ),
        )
        raise ValueError(
            f"reconstruction:{result.failure_kind}:{result.feature_id}:{result.error}"
        )
    roots = [r["body"] for r in source["result_bodies"]]
    if any(b not in result.bodies for b in roots):
        raise ValueError("reconstruction:missing_result_root")
    dump(
        destination / "reconstruction.json",
        dict(
            success=True,
            result_bodies=roots,
            checkpoints=result.checkpoints,
            owner_mapping="CRS executor output declarations",
            final_geometry="declared result roots",
            native_blocks=sampled,
        ),
    )
    return (
        bindings,
        binding_errors,
        dict(
            native_seconds=time.monotonic() - native_started,
            native_blocks=sampled,
            max_candidate_bank=max_bank,
        ),
    )
