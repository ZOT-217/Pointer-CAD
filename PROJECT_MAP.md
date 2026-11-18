# Project map

当前主线由训练 `71742189` 与推理 `1e4c284 → 0a36086` 合并而来；整理不修改 PCAD 模型、DDP 算法或表示设计。

| 职责 | 代码 |
|---|---|
| 96 + 1024 语法、参数 | `pcad_extended/grammar.py`、`numeric.py`、`normalization.py` |
| 监督、依赖剪枝 | `pcad_extended/producer.py`、`pruning.py` |
| 候选几何、Native | `pcad_extended/native.py`、`native_inputs.py`、`model.py:GeometryEncoder`、`models/brep_embed.py` |
| Qwen3.5-2B | `models/crs_pointercad/backbone_qwen35.py` |
| 图像、点云融合 | `pcad_extended/inputs.py`、`pointcloud.py`、`model.py` |
| 正式训练 | `scripts/train_pcad_rgb_point.py`；`scripts/run_pcad_rgb_point.sh`；`launch_pcad_rgb_point.sh` |
| DDP / 采样 / 恢复 | `scripts/token_v1_distributed.py`；`pcad_extended/sampling.py`、`checkpoint.py`、`batchnorm.py`、`nonfinite.py` |
| 推理、执行、STEP | `pcad_extended/generation.py`、`decoding.py`、`inference.py`、`runtime.py`、`export.py`；`scripts/pcad_infer_parallel.py` |
| 独立 CadQuery 对照 | `oneshot/`（训练来自 dab3f080；评测来自 aafe008）、`parallel_eval/` |

CRS/Native 包来自 `../CAD-MLLM-Pipeline/src`。当前 launcher 默认使用 `../experiments/runtime/qwen35` 与 `utonia-small`，支持已有环境覆盖参数。历史 B+ 和 baseline 代码未作为当前 PCAD 训练入口。

冻结训练 checkout `../experiments/mixed500k-strict-frame-20261108-preparation/code` 保持 `71742189`，仅供已有实验复现；不在该目录开发。Zero2CAD 是外部比较基线。旧源码目录下的 outputs 或环境符号链接是资产位置，不是活动 worktree。

从 [CODE_READING_GUIDE.md](CODE_READING_GUIDE.md) 开始人工审阅。表示规则见 [docs/STRICT_PCAD.md](docs/STRICT_PCAD.md)，未决问题见 [KNOWN_ISSUES.md](KNOWN_ISSUES.md)，数据发布见 [../CAD-MLLM-Pipeline/DATA_RELEASE.md](../CAD-MLLM-Pipeline/DATA_RELEASE.md)。
