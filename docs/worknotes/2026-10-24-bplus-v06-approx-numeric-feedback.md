# B+ v0.6 Approximate Numeric Feedback Preparation

Base: `31d1d25`. This prepares a single-sample causal diagnostic on the first Sketch of `sample-20329` using final checkpoint step 10966. No ACP job has been started by Codex.

The inference predictor adds optional `raw`, `sig6` (`.6g`) and `fixed3` (`.3f`) scalar feedback formats. `raw` remains the default. Short formatting is applied only to Scalar Head `LENGTH` values in live local Sketch Line endpoint slots; Record Head outputs, non-Line geometry, and other numeric fields retain the existing serialization. The formatted atom is encoded once and the same value is appended to the Qwen context and sent to the CAD Worker. Trace rows retain the model value, written value, role, both token counts and IDs, written token pieces, and whether a nonzero value rounded to zero.

`max_atoms_per_action=0` disables only the external per-Action Atom bound. The probe uses the model's configured Qwen context capacity as its context limit and a 900-second wall-time deadline for each request. It tries `.6g` from the correct 53-Atom GT prefix, followed by `.3f` only if `.6g` does not autonomously close and commit. A successful prefix mode triggers one empty-state `image_to_cad` run with the same mode and `max_actions=1`.

## Targeted Validation

- `tests/test_pointer_v06_inference.py`: checks `.6g` and `.3f` output, unchanged `raw` default, restricted scope, zero-rounding diagnostics, and that a following Qwen Forward consumes the formatted Token embeddings.
- `tests/test_pointer_v06_freegen_benchmark.py`: exercises the zero Atom limit through 4097 continued atoms before model-selected `<es>`, beyond the previous default bound of 4096.
- Curve-4 margin summaries are comparable to the GT exit only if all preceding discrete Atoms match; numeric drift is allowed. The dedicated CPU test rejects changed Grammar/curve branches and nonnumeric content in a GT numeric slot.
- The raw comparison row is reconstructed from the saved Numeric Rescue summary/trace; its total generated Qwen Subtokens are re-encoded with the exact loaded checkpoint tokenizer because the original prefix trace did not record that total. The historical raw GPU run is not repeated.
- GPU quality and latency results are pending; no result is inferred from preparation tests.

See [the experiment config](../../benchmarks/pointer_v06_approx_numeric_feedback_20261024/config.json) and [ACP command](../../benchmarks/pointer_v06_approx_numeric_feedback_20261024/report.md).
