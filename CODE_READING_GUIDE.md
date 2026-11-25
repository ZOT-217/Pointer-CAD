# Model code reading guide

先看数据适配主干：Pipeline `dataset/records.py:prepare_record` → 本仓库 `producer.py:compile_record` → `admission.py:require_active_results` → `production_native.py:write_snapshot` / `execution_bindings` → `supervision.py:compile_supervision`。输入必须是已剪枝并通过 CRS 重建的上游记录。Native 保存采样而非学习后的 embedding；后者在训练时由 geometry encoder 生成。编译器当前在保存的来源状态上检查 action，不证明量化 token 从零连续重建正确。

批处理从 `scripts/pcad_shards.py` 入手：`prepare` 读取已完成的上游单元，`produce` 编译，`merge --training-conditioning rgb` 或 `rgb-point` 写出正式 reader 接受的 `training-ready` 索引。命令和 AFS staging 要求见 Pipeline 的 [DATA_RELEASE.md](../CAD-MLLM-Pipeline/DATA_RELEASE.md#新的上下游生产边界)。

然后 `docs/STRICT_PCAD.md`，然后沿正式训练入口与一次 action 的调用路径阅读。

1. `scripts/train_pcad_rgb_point.py:main` 读取 config，`pcad_extended/training_data.py:FinalRelease` / `Actions` 取已准入 record 和 action。正式 launcher 是 `scripts/launch_pcad_rgb_point.sh`，环境 wrapper 是 `scripts/run_pcad_rgb_point.sh`。不要从旧 `train.py` 或旧 B+ trainer 开始。
2. `inputs.py:matched_record` 校验 source / record_key / identity / split 与 canonical RGB 对应；`ordered_rgb` 固定 00…07。`multimodal_inputs` 读取八张 256×256 RGB，经 Qwen processor 构造输入；有点云时加入 point slots，末尾另外留一个当前 CAD state context slot。
3. `native_inputs.py:NativeInputCache` / `native.py:FrozenState` 读当前 action 的 Native；`model.py:GeometryEncoder.forward` 用 UV-Net curve/surface + B-Rep GNN 生成候选。BODY 池化 face vectors；PROFILE 组合曲线/loop/frame；SKETCH_REFERENCE 编码已提交引用。结果是 CandidateKey → `[128]` embedding，五类 bank 由 `runtime.py:candidate_snapshot` / grammar 定义。
4. `model.py:build_model` → `models/crs_pointercad/backbone_qwen35.py:load_qwen35` / `inject_lora`。当前是 Qwen3.5-2B，language LoRA rank 8 / alpha 32，视觉 encoder frozen。`PCADModel.encode_conditioning` 只缓存 frozen RGB/Utonia 输出；`prefix` 每次用当前可训练 projector 组合输入。
5. `model.py:prepare_action` / `finish_action` / `action_losses`：单个 `value_head` 预测 1120-way label/value；128D `pointer_head` + `score` 在 typed candidates 上打分；`feedback` 将选中真实 candidate embedding 投影到 hidden width，供后续 token 使用。不是只反馈候选编号。
6. DDP 走 `scripts/token_v1_distributed.py`，采样 `sampling.py:action_blocks`，恢复 `checkpoint.py`。保持现有 DDP.forward、unused parameter、idle rank、tail loss 归一化、optimizer/RNG/BN 恢复。`batchnorm.py`、`nonfinite.py` 是当前数值恢复路径。此次没有改 trainer/DDP，也没有重跑 GPU/DDP 验证。
7. 推理：`scripts/pcad_infer.py` / `pcad_infer_parallel.py` → `generation.py:load_checkpoint` / `run_records` → `inference.py:rollout` → `decoding.py:ActionDecoder` → `runtime.py:Lowerer` / `execute` / `commit` → `export.py` 写 STEP/CRS。只有执行成功才提交状态；`<em>` 返回 active bodies，没有末态 Body pointer。

## Point cloud：请按此路径人工审阅

生产入口在 Pipeline `deployments/three_source_points/` 与 `src/cadquery2crs/cq_assets/`，见其 [reading guide](../CAD-MLLM-Pipeline/CODE_READING_GUIDE.md)。模型真实路径：

| 步骤 | 数据、shape 与配置 |
|---|---|
| `pointcloud.py:load_pointcloud(record, kind='surface')` | AssetReader → NPZ；明确要求 `points_cad_mm`；乘 `.001` 一次变成 world metres。`PointCloud.coord/normal/color` 各 `[N,3]`；无 recenter；无颜色时填零 |
| `inputs.py:multimodal_inputs(..., use_point=True)` | 当前正式 adapter 要求 N=8192 且 normals 存在；最多 128 个 distinct-coordinate point slots，另加一个 CAD context slot |
| `FrozenUtonia.forward` | 官方 point-transformer-v3==0.1.2 的 frozen Utonia-Small，FP32/eval/no-grad；`grid_size_m=.001`，`scale=1`，`center=False`，`pick='first'`。返回对齐输入的 `[N,C]` |
| `spatial_reduce(features, coord, count=128)` | 去重坐标 → deterministic FPS → Voronoi 均值。返回 pooled `[128,C]`、geometry `[128,12]`、mask `[128]`；12 项是 local centroid/extent 与 cloud centroid/extent |
| `PointCloudConditioner` | feature `LayerNorm(C)→Linear(C,H)`；geometry `Linear(12,H)→GELU→Linear(H,H)`；求和，mask 去掉空 region。通用 forward 为 `[B,128,H]` + `[B,128]` |
| `model.py:build_model` | 当前实际构造 **feature_dim=972**，hidden_size 来自 Qwen config，token_count=128。`from_example` 存在，但正式路径没有调用它 |
| `encode_conditioning` / `prefix` | 缓存 frozen region 特征；当前 projector 输出 `[K,H]` 写入 `[1,L,H]` 的 point_start:point_start+point_count，K≤128；末尾 CAD state slot 加 pooled geometry。沿用 Qwen position IDs / attention |

配置关键项：`model`、`point_weights`（null=图像路径，非 null 激活点云）、`batch_actions=2`、`cache_frozen_conditioning`、`native_bf16`、`require_fast_path`，以及 training/canonical indexes。以真实 config 为准，不由 encoder 是否存在推断实验模态。图像-only 准入 cohort 仍可能要求多模态资产就绪。

Image+PC→CadQuery 对照另在 `oneshot/image_point.py` / `pointcloud_encoder.py`，与 PCAD 输出目标不同；其 trainer 来自 dab3f080，评测扩展来自 aafe008。没有把旧 CQ trainer 合入 PCAD 的 DDP。

此路线只描述实现。点云质量/embedding 问题与 token 重建修复均未在此次整理中诊断或实施。

Sketch frame v2：`grammar.py:sketch_placement` 决定 cplane 无额外placement、pface带offset；`encoder.py:Encoder.action` → `geometry.py:encode_cs/decode_cs` → `runtime.py:Lowerer.action`。显式frame直接重建，FACE分支按偏移平面方程恢复原点。旧监督/checkpoint必须由旧冻结版本读取，不直接进入本版本。
