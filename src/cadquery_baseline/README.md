# CadQuery baseline

Train and generate complete CadQuery programs from images, with optional point cloud input. Start with `train.py`, `data.py` and `image_point.py`. The common Qwen utilities are in `pcad_extended.networks.qwen35`; this baseline has its own loss, point cloud adapter and checkpoint path.

Use `scripts/run_cadquery.sh` for image-only module entrypoints or `scripts/launch_cadquery_training.sh` / `scripts/launch_cadquery_inference.sh` for the image-plus-point-cloud runs. Pass the experiment config explicitly. Offline evaluation is in `cad_evaluation` and reads saved generations.
