# CadQuery baseline

Train and generate complete CadQuery programs from images, with optional point cloud input.

| Directory | Start here |
| --- | --- |
| `data/` | `programs.py`: read views, build the prompt, and tokenize the target program. The `prepare*` modules prepare experiment indexes. |
| `conditioning/` | `image_point.py`: assemble the image + point inputs; `pointcloud_encoder.py`: embed the points. |
| `training/` | `train.py`: loss, validated distributed training, checkpoints, and resume. |
| `inference/` | `generate.py` for image input; `generate_image_point.py` for image + point input; `generate_parallel.py` for sharding and resume. |
| `execution/` | `execute_worker.py`: turn a generated CQ program into a STEP file inside the evaluation sandbox. |

The baseline shares Qwen utilities with `pcad_extended.networks.qwen35` and keeps its own objective, point cloud adapter, and checkpoints. Use `scripts/run_cadquery.sh` for image-only module entrypoints or `scripts/launch_cadquery_training.sh` / `scripts/launch_cadquery_inference.sh` for image + point runs. Pass the experiment config explicitly.

Evaluate saved programs through `cad_evaluation.evaluate_cadquery`. It runs CQ in isolation and compares the resulting STEP files with references.
