# Project map

当前主线由训练 `71742189` 与推理 `1e4c284 → 0a36086` 合并而来；整理不修改 PCAD 模型、DDP 算法或表示设计。

路径默认相对于 `src/pcad_extended/`，命令和历史比较入口相对于仓库根。

| 职责 | 代码 |
|---|---|
| 96 + 1024 语法、参数 | `representation/grammar.py`、`representation/numeric.py`、`representation/normalization.py` |
| PCAD 单样本编译 | `build/compile.py`、`build/admission.py`、`build/prefixes.py`、`build/snapshots.py`、`build/bindings.py`、`build/supervision.py` |
| 批量调度、续跑、合并 | `../CAD-MLLM-Pipeline/scripts/production/pcad.sh` |
| 候选几何、Native | `candidates/native.py`、`candidates/native_inputs.py`、`networks/geometry_encoder.py:GeometryEncoder`、`candidates/brep_sampling.py`、`networks/brep.py` |
| Qwen3.5-2B | `src/cad_backbones/qwen35.py`（仓库根路径，CQ 共用）；`networks/qwen35.py` 适配 PCAD 动作序列 |
| 图像、点云融合 | `conditioning/inputs.py`、`conditioning/pointcloud.py`、`networks/model.py` |
| 正式训练 | `training/train.py`；`scripts/run_pcad_rgb_point.sh`；`scripts/launch_pcad_rgb_point.sh` |
| DDP / 采样 / 恢复 | `training/distributed.py`、`training/batching.py`、`training/sampling.py`、`training/nonfinite.py`、`networks/checkpoint.py`、`networks/batchnorm.py` |
| 推理、执行、STEP | `inference/generation.py`、`inference/decoding.py`、`inference/rollout.py`、`execution/executor.py`、`inference/export.py`；`scripts/launch_pcad_inference.sh` |
| 独立 CadQuery 对照 | [src/cadquery_baseline/](src/cadquery_baseline/README.md)，训练与推理独立于 PCAD |
| 离线评测 | [src/cad_evaluation/](src/cad_evaluation/README.md)：并行评测 CQ；几何评分接收预测与参考 STEP；PCAD 评测入口尚未接线 |

依赖剪枝已前移到 Pipeline `crs/pruning.py`。新 producer 只接受其 `dataset/records.py` 生成的 prepared 样本；历史 overlay 重映射只保留在 Git 历史及原冻结 producer。上游有效性与 PCAD 可训练性分别判定，结束符规则未变。

CRS/低层 Native 包来自 `../CAD-MLLM-Pipeline/src`。当前 launcher 默认使用 `../runtime/model/qwen35` 与 `utonia-small`，支持已有环境覆盖参数。历史 B+ 和 baseline 代码未作为当前 PCAD 训练入口。

冻结训练 checkout 在 `../archive/pcad-training-71742189`，保持 `71742189`；实验目录的 `code` 链接指向它。Zero2CAD 比较代码在 `../archive/zero2cad_rp`。新开发只使用本仓库。

目录和 IO 规则见 [../WORKSPACE.md](../WORKSPACE.md)。当前 launcher 启用存在的本地 `CAD_MLLM_PATH_MAP`；asset reader 和训练索引适配器在内存中解析搬迁路径，不重写已发布索引或改变 checkpoint 的 index fingerprint。训练/推理预先将所需资产 staging 到 AFS，沿用现有 AOSS mirror/range reader；不在训练步内回退读取 AOSS。

从 [CODE_READING_GUIDE.md](CODE_READING_GUIDE.md) 开始人工审阅。表示规则见 [docs/STRICT_PCAD.md](docs/STRICT_PCAD.md)，未决问题见 [KNOWN_ISSUES.md](KNOWN_ISSUES.md)，数据发布见 [../CAD-MLLM-Pipeline/DATA_RELEASE.md](../CAD-MLLM-Pipeline/DATA_RELEASE.md)。
