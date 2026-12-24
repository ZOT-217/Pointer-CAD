# CadQuery baseline

Train and generate complete CadQuery programs from eight views, with optional surface point cloud conditioning.

| Read | Responsibility |
| --- | --- |
| `model.py` | Build the model using [`cad_backbones/qwen35.py`](../cad_backbones/qwen35.py), add the point wrapper when enabled, and load adapter weights. |
| `data/records.py` | Identify and read complete release records and resolve optional point locators. Asset bytes come from the Pipeline's `cad_mllm_assets` reader. |
| `data/programs.py` | Read the eight views, build the prompt, and tokenize the target program. |
| `run_io.py` | Write run metadata and compute file digests for input and checkpoint checks. |
| `conditioning/` | `pointcloud_encoder.py` embeds points. `image_point.py` inserts the embeddings into the Qwen sequence. |
| `training/` | `train.py` runs training and resume. `distributed.py` supplies DDP and sampling. `validation.py` reports held-out token loss. |
| `inference/` | `generate.py` uses the modality stored in the checkpoint. `generate_parallel.py` handles parallel point generation and shard resume. Set `gpu_count` in the deployment configuration to select the number of workers. The default is two. |

Use `scripts/run_cadquery.sh -m cadquery_baseline.inference.generate` for image checkpoints and the same module through `scripts/run_cadquery_image_point.sh` for Image+Point checkpoints. The latter uses the Utonia environment. For an indexed record, get point locators from the index. For a single example, pass `--images` with `--pointcloud` when using an Image+Point checkpoint. The training and parallel inference launchers take an explicit experiment configuration.

Standalone commands live in [scripts/cadquery](../../scripts/cadquery). Use `bind_release.py` to bind a historical Mixed500K config to a published release, `prepare_image_point.py` to add point conditioning and report locator coverage, or `smoke_image_point.py` to manually verify a small real-asset run. Invoke them from the repository with the appropriate runtime wrapper, such as `scripts/run_cadquery_image_point.sh scripts/cadquery/smoke_image_point.py --help`. Existing runs use their saved `config.json`.

Run saved programs and score their STEP outputs through [cad_evaluation](../cad_evaluation/README.md). Its sandbox invokes `execute_cadquery_worker.py`. The earlier pilot, fixed four-H100 check, and program-length inventory remain on `archive/cadquery-baseline-pre-cleanup-20261126`.
