# Independent Image / Image+Point Cloud → CadQuery comparison

The training/restart path is preserved from dab3f080; reviewed generation/execution/evaluation extensions from aafe008. Read train.py → data.py / image_point.py → generate_image_point.py → execute_worker.py. parallel_eval/ supplies the independent evaluation contract. This is a CadQuery-program objective, not PCAD action supervision.

Use scripts/run_exp3.sh or scripts/run_image_point.sh with the corresponding frozen experiment config. Paths now use experiments/runtime. No training or GPU generation was run during consolidation. Existing experiment data, weights and results retain their original paths. Point-cloud embedding is awaiting manual review; see the root CODE_READING_GUIDE.md.
