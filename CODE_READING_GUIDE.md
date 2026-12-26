# Model code reading guide

下面的 PCAD 模型路径默认相对于 `src/pcad_extended/`。单样本入口 [compile_record](src/pcad_extended/build/compile.py) 接收已剪枝、已回放的 CRS 样本。`build/admission.py` 检查末态，`build/supervision.py` 检查数值范围，`build/prefixes.py` 回放，`build/bindings.py` 对齐选择和候选对象，`build/snapshots.py` 写 Native，最后编译动作和指针。批量调度归数据仓库的 `scripts/production/pcad.sh` 管理。

当前 [图像配置](scripts/prepare_image_run.py) 开启 `entity_prefix`：[空间编码](src/pcad_extended/networks/spatial.py) 给五类对象增加位置与范围，[历史记录](src/pcad_extended/conditioning/history.py) 保留每次对象选择的角色，[上下文构造](src/pcad_extended/networks/entity_prefix.py) 按历史、当前对象和进度排列向量。下文点云分支的几何平均池化不适用于这一配置。

1. `training/train.py:main` 读取 config，`training/data.py:FinalRelease` / `Actions` 取已准入 record 和 action。正式 launcher 是 `scripts/launch_pcad_rgb_point.sh`，环境 wrapper 是 `scripts/run_pcad_rgb_point.sh`。
2. `conditioning/inputs.py:matched_record` 校验 source / record_key / identity / split 与 canonical RGB 对应；`ordered_rgb` 固定 00…07。`multimodal_inputs` 读取八张 256×256 RGB，经 Qwen processor 构造输入；有点云时加入 point slots，末尾另外留一个当前 CAD state context slot。
3. `candidates/native_inputs.py:NativeInputCache` / `candidates/native.py:FrozenState` 读当前 action 的 Native；`networks/geometry_encoder.py:GeometryEncoder.forward` 用 UV-Net curve/surface + B-Rep GNN 生成候选。BODY 池化 face vectors；PROFILE 组合曲线/loop/frame；SKETCH_REFERENCE 编码已提交引用。结果是 CandidateKey → `[128]` embedding，五类 bank 由 `execution/state.py:candidate_snapshot` / grammar 定义。几何 BN 在训练、验证和自由推理中均使用本次编码调用内部的统计量，不跨零件或 rank 汇总。训练仍更新并存档 running buffers；eval 不读取或写入它们。首层 Surface BN 保留 FP64 统计。池化后只有一行时，以同一组 γ/β 在特征通道内做 LayerNorm；单条物理图边的正反向副本在曲线编码和融合时按一个观测处理。卷积阶段仍使用空间采样统计。
4. `networks/model.py:build_model` → 仓库根下 `src/cad_backbones/qwen35.py:load_qwen35` / `inject_lora`。当前是 Qwen3.5-2B，language LoRA rank 8 / alpha 32，视觉 encoder frozen。`networks/qwen35.py` 负责 PCAD 动作的序列位置和语言模型调用。`PCADModel.encode_conditioning` 只缓存 frozen RGB/Utonia 输出；`prefix` 每次用当前可训练 projector 组合输入。
5. `networks/model.py:prepare_action` / `finish_action` / `action_losses`：单个 `value_head` 预测 1120-way label/value；128D `pointer_head` + `score` 在 typed candidates 上打分；`feedback` 将选中真实 candidate embedding 投影到 hidden width，供后续 token 使用。不是只反馈候选编号。
6. DDP 走 `training/distributed.py`，Batch2 走 `training/batching.py`，采样 `training/sampling.py:action_blocks`，恢复 `networks/checkpoint.py`。保持现有 DDP.forward、unused parameter、idle rank、tail loss 归一化、optimizer/RNG/BN 恢复。`networks/batchnorm.py`、`training/nonfinite.py` 是当前数值恢复路径。迁移沿用已有实现。
7. 推理：`scripts/launch_pcad_inference.sh` → `inference/parallel.py` / `inference/cli.py` → `inference/generation.py:load_checkpoint` / `run_records` → `inference/rollout.py:rollout` → `inference/decoding.py:ActionDecoder` → `execution/lowering.py:Lowerer` / `execution/executor.py:execute` / `commit` → `inference/export.py` 写 STEP/CRS。只有执行成功才提交状态；`<em>` 返回 active bodies，没有末态 Body pointer。

## Point cloud：请按此路径人工审阅

表面点云来自数据仓库 `src/cadquery2crs/cq_assets/mesh_area.py`，与 `interior.py` 的体积采样不同。以下是可选点云配置的模型路径：

| 步骤 | 数据、shape 与配置 |
|---|---|
| `conditioning/pointcloud.py:load_pointcloud(record, kind='surface')` | AssetReader → NPZ；明确要求 `points_cad_mm`；乘 `.001` 一次变成 world metres。`PointCloud.coord/normal/color` 各 `[N,3]`；无 recenter；无颜色时填零 |
| `conditioning/inputs.py:multimodal_inputs(..., use_point=True)` | 当前正式 adapter 要求 N=8192 且 normals 存在；最多 128 个 distinct-coordinate point slots，另加一个 CAD context slot |
| `FrozenUtonia.forward` | 官方 point-transformer-v3==0.1.2 的 frozen Utonia-Small，FP32/eval/no-grad；`grid_size_m=.001`，`scale=1`，`center=False`，`pick='first'`。返回对齐输入的 `[N,C]` |
| `spatial_reduce(features, coord, count=128)` | 去重坐标 → deterministic FPS → Voronoi 均值。返回 pooled `[128,C]`、geometry `[128,12]`、mask `[128]`；12 项是 local centroid/extent 与 cloud centroid/extent |
| `PointCloudConditioner` | feature `LayerNorm(C)→Linear(C,H)`；geometry `Linear(12,H)→GELU→Linear(H,H)`；求和，mask 去掉空 region。通用 forward 为 `[B,128,H]` + `[B,128]` |
| `networks/model.py:build_model` | 当前实际构造 **feature_dim=972**，hidden_size 来自 Qwen config，token_count=128。`from_example` 存在，但正式路径没有调用它 |
| `encode_conditioning` / `prefix` | 缓存 frozen region 特征；当前 projector 输出 `[K,H]` 写入 `[1,L,H]` 的 point_start:point_start+point_count，K≤128；末尾 CAD state slot 加 pooled geometry。沿用 Qwen position IDs / attention |

配置关键项：`model`、`point_weights`（null=图像路径，非 null 激活点云）、`batch_actions=2`、`cache_frozen_conditioning`、`native_bf16`、`require_fast_path`，以及 training/canonical indexes。以真实 config 为准，不由 encoder 是否存在推断实验模态。图像-only 准入 cohort 仍可能要求多模态资产就绪。

Image+PC→CadQuery 对照另在 `src/cadquery_baseline/conditioning/image_point.py` / `pointcloud_encoder.py`，与 PCAD 输出目标不同；两种 CQ 模态共用 `src/cadquery_baseline/model.py` 和 `inference/generate.py`。准备配置和 smoke 命令见 `scripts/cadquery/`；保存的程序由 `src/cad_evaluation/execute_cadquery_worker.py` 在评测沙箱里执行。

此路线只描述实现。点云质量/embedding 问题与 token 重建修复均未在此次整理中诊断或实施。

Sketch frame v2：`representation/grammar.py:sketch_placement` 决定 cplane 无额外placement、pface带offset；`representation/encoder.py:Encoder.action` → `representation/geometry_codec.py:encode_cs/decode_cs` → `execution/lowering.py:Lowerer.action`。显式frame直接重建，FACE分支按偏移平面方程恢复原点。旧监督/checkpoint必须由旧冻结版本读取，不直接进入本版本。
