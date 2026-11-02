# Qwen3.5-2B B+ Backbone — 2026-11-02

独立分支 `feature/qwen35-backbone-20261102`，基于冻结的 `43c55ab`。本次只修改 Backbone 边界、processor 调用参数和新 checkpoint 推理分发；不改变 Sketch grammar、NumericEncoder/Pointer objective、CandidateBank 生产或 Mixed500K index/sampling。

## 结论与验收范围

Qwen3.5-2B 的真实 B+ 训练与 autoregressive inference 路径已通过有界验收，包括完整 8-view conditioning、真实 Native 状态、task heads、指针反馈、数值回写、3 次 optimizer update 和真实 CAD worker 提交一个完整动作。没有运行完整 epoch 或 500K 训练。

缓存通过 FP32 严格对照和 BF16 有界误差对照；**BF16 cached 与 uncached 不逐元素等价，也不保证生成数值字符串相同**。正式数值精度评估必须固定 cache 模式。此次不是已训练 CAD 生成质量评估。训练短测仅用已有四记录 smoke selection 中的 sample-20329 的前三个 action（Sketch/Extrude/Sketch），不代表 Mixed500K 全部来源和 Pointer 类型。

最后的 Mixed500K 必须使用 `config/qwen35_bplus_backbone.json` 中的新构建入口。冻结的旧 Qwen2.5 trainer/experiment 保留原样，不能把旧 launch script 当作已迁移的 Mixed500K launcher。

## 加载与视觉/位置接口

- 使用 `Qwen3_5ForConditionalGeneration`，禁止 Qwen2/text-only fallback。配置从本地读取，缺失或尺寸不匹配的模型组件直接失败。实际 loader 的 missing/unexpected/mismatched/error 均为空；没有重复模型 SHA/tensor 全量审计。
- 24 个语言层：18 DeltaNet + 6 full attention；语言 hidden=2048；视觉 hidden=1024、merger output=2048。
- 读取 `base_model.model.visual.pooler_output`；仅对已验证 RGB 图像编码一次、按图像顺序 scatter。8 张 256×256 RGB → 8 个 `[1,16,16]` grid → 512×2048 features。
- 单张视图与八张批量的逐视图 feature 对照通过；图像 token 中实际注入的 tensor 与视觉输出相同，置零图像特征会改变最后一个语言 hidden state。
- special tokens：image=248056、vision_start=248053、vision_end=248054；loader 显式检查 processor/model 对应关系。`load_processor` 给 B+ chat template 设置 `enable_thinking=False`。
- `_vlm_position_ids` 返回 `[4,B,L]`：物理 text offset + 官方 temporal/height/width 三轴。调用 Qwen3.5 官方 `get_rope_index` 并显式提供 `mm_token_type_ids`，不复用 Qwen2.5 的函数参数和 rope 假设。`mrope_interleaved=true`、partial rotary factor=0.25 由原生语言模型处理。
- action-local cache 在 Native 状态改变时仍由原 `ModelPredictorV06._reset_cache()` 重建；追加 token 时切片完整四轴 positions，物理 offset 仅用于校验。多 token 追加走原生 DeltaNet chunk continuation。

## LoRA 与梯度

语言 LoRA 明确覆盖：Attention `q_proj/k_proj/v_proj/o_proj`、DeltaNet `in_proj_qkv/in_proj_z/in_proj_a/in_proj_b/out_proj`、MLP `gate_proj/up_proj/down_proj`。rank=8、alpha=32，正式默认 dropout=0.1，数值对照实验使用 dropout=0。

| 配置 | adapter 模块 | LoRA 参数 | B+ 总 trainable 参数 |
|---|---:|---:|---:|
| 冻结视觉 | 186 | 8,409,600 | 29,391,011 |
| 视觉 attention LoRA | 234 | 9,589,248 | 30,570,659 |

所有 186 个语言 adapter 的 A/B 共 372 个参数 tensor 在三个 action 后均有非零梯度。视觉配置只覆盖 24 层 attention 的 qkv/proj；精确完整模块名避免误命中 patch Conv3d，merger/vision MLP 仍冻结。两个独立 minibatch 验证了视觉 adapter 梯度与每次 forward 重新编码。启用视觉 LoRA 时，训练中传入 cached visual_features 会报错，必须传 pixels。

语言 LoRA 的 BF16 参数约 16.04 MiB；同 dtype gradient + Adam 两个 moment 额外约 48.12 MiB（合计约 64.16 MiB，不含 activation）。若 trainer 使用 FP32 moment，则合计约 96.24 MiB。视觉 LoRA 额外参数约 2.25 MiB。完整模块/梯度清单见 JSON receipts。

无意遗漏的语言 Linear projection：无。LM head、token embedding、norm、DeltaNet conv/A_log/dt_bias 明确冻结。未被三个 action 覆盖的 EDGE/BODY/部分 record/task 参数不宣称已获梯度。现有 B+ `_native_maps` 消费 UV-Net 的 pre-GNN pointer outputs，因此 graph encoder/decoder 分支没有 loss 梯度；这是已有数据流，本次未改 GNN 目标。Native UV-Net、candidate encoder、128-D pointer 和 2048-D feedback 接口已实测工作。

## Cache 精度与实现

本地 Transformers 的 `LinearAttentionLayer` 用 BF16 conv dtype 初始化 recurrent state，会把 DeltaNet 产生的 FP32 state 降精度。新增局部 cache layer 仅修复 recurrent storage：保持 FP32，其余 Attention KV、conv update、recurrent kernel、长度计算继续用 HF 实现。不修改安装目录，不转换成旧 KV tuple。

18 层 recurrent state 的 shape 为 `[B,16,128,128]`，batch=1 共 18 MiB FP32；conv 为 `[B,6144,4]`；6 层 attention KV 为 `[B,2,L,256]`。单元测试覆盖 BF16 conv 与 FP32 state 分离、多次 state 更新、短 prefill、单 token、多 token、padding 和错误 offset 拒绝。

完整 2B FP32 control 的 max absolute error ≤0.000502、relative L2 ≤8.17e-6，`atol=rtol=1e-3` 全部通过。该成功诊断复用于后续 run，避免共享 GPU 重复全模型 FP32 转换。

BF16 complete-action 比较：prefill 完全相同；单 token / 7 token / 213 token 追加的 relative L2 分别约 2.80% / 1.91% / 1.54%。严格 `atol=.08, rtol=.03` 的逐元素判据有失败，receipts 原样保留。采用独立 FP32 control + BF16 relative-L2 <3.5% + 实际 heads/pointer/grammar 决策检查作为本次工程验收，不能据此声称 cache-on/off 的完整生成轨迹相同。实际数值预测会有约 0.03 的差别；不改 numeric formatting/objective 来掩盖它。

## GPU 结果与 heads 初始化

实际设备是 **H100 MIG 3g.40gb**，不是完整 80GB。模型计算使用 BF16、SDPA 和 Transformers 原生 Torch DeltaNet；未启用 FLA/causal-conv1d 加速。性能数字是此短样本的实测，不外推 500K。

| 测试 | 结果 |
|---|---|
| 一个完整动作 prefix | 573 conditioning positions；总长 794 |
| 三个真实 minibatch，local batch=1 | loss 17.9652 / 6.9492 / 19.3974，loss/grad 均有限 |
| 对应 forward/backward/update | 1.335 / 1.547 / 1.512 秒，约 0.68 actions/s |
| 默认冻结视觉训练峰值 | 5,240,066,560 bytes，约 4.88 GiB allocated |
| 独立视觉 LoRA 两个 minibatch | loss 12.1459 / 5.7731，3.443 / 1.890 秒 |
| 视觉 LoRA 训练峰值 | 5,105,905,152 bytes，约 4.76 GiB allocated |
| 实际 action generation | 固定 TranslateTransform 语法分支；模型预测 BODY 与 VECTOR3、numeric token 回写、混合 cache；真实 CAD commit 成功 |
| checkpoint | 新 Qwen3.5 schema 保存 smoke step=3，通过正式推理 loader 回读并再次完成视觉/cache 检查 |

显存是当前进程的 `max_memory_allocated`，不包含其他 session。曾在共享 GPU 上重复 FP32 控制时 OOM；随后复用已通过的 FP32 receipt，BF16 两组 smoke 都完成。两三个 step 不构成长程稳定性或最大 batch 上界证明。

62502 从既有 AOSS export 读取，仅复制到本 worktree outputs；原 checkpoint 未修改。旧 LoRA、optimizer、Native/candidate encoder 权重均未迁移。仅 Grammar、Scalar/Record、Pointer query 和 feedback heads 做一次显式 schema 匹配导入，对照时其余模块、图像、监督与样本相同，之后恢复 fresh heads 再做训练。

| 同样的 action | fresh heads loss | 62502 heads loss |
|---|---:|---:|
| 0 | 17.9652 | 16.5360 |
| 1 | 6.9645 | 8.5969 |
| 2 | 17.5191 | 45.0065 |

旧 heads 的 Grammar loss 在三个 action 均更高；Scalar/Record 有好有坏。此对照包括 feedback 对 hidden 的影响、candidate encoder 保持 fresh，不能归因于单个 head。建议默认 fresh initialization；是否单独复用部分 head/encoder 由 Sketch/Pointer Sessions 的更大配对验证决定。

## 集成 API

```python
from models.crs_pointercad.backbone_qwen35 import (
    build_model, load_processor, checkpoint_payload, initialize_task_heads,
)
from models.crs_pointercad import Stage2QwenCollator
from models.crs_pointercad.inference_v06 import ModelPredictorV06

path = '/mnt/afs/L202500475/hf-data/models/Qwen3.5-2B'
processor = load_processor(path)
model = build_model(grammar, 'cuda:0', model_path=path,
                    vision_lora=False, gradient_checkpointing=True)
collator = Stage2QwenCollator(processor, grammar_vocabulary=grammar)
# 原 training_action_loss_v06 / training_action_losses_v06 继续使用。
# 冻结视觉可复用 model.encode_visual(...)；vision_lora=True 每步传 pixels。
model.language_model.gradient_checkpointing_disable()
model.eval()
predictor = ModelPredictorV06(model, processor, grammar_labels, use_cache=True)
# 继续使用现有 continue_from_state / image_to_cad。
payload = checkpoint_payload(model, grammar_labels, global_step=step)
```

`language_model` / `vision_model` 是 properties，不重复注册模型参数。Sketch/Pointer 可继续使用 `_prepare_embeddings`, `_vlm_position_ids`, `_backbone_forward`, `grammar_head`, `numeric_heads`, `candidate_view`, `query_heads.score`, `feedback_for`。共享 `model.py` 只添加 dispatch/config/properties，grammar/objectives 不变。当前分支的 numeric feedback 仍是原 `numeric_atom` 的序列化数字 → tokenizer → token embedding；未新增连续 NumericEncoder，也不宣称验证未来的 NumericEncoder objective。新 encoder 可在同一 inputs_embeds 边界接入，再由所属 Session 验证。

新格式是 `pointer-bplus-qwen35-v1`，保存当前 Qwen3.5 LoRA 和全部非 backbone task state，**不保存或导入旧 optimizer**。`scripts/infer_pointer_v06.load_model` 按显式新格式分发；CLI 同步选择 Qwen3.5 processor。旧格式继续原路径。该格式针对本 API 的 canonical rank=8、alpha=32、v0.5 numeric heads；其他拓扑必须扩展 schema，不能伪装。

## 复现与依赖

使用本地 `/root/miniconda/envs/zero2cad-rp/bin/python`（Python 3.11、Torch 2.13.0+cu130、Transformers 5.14.0.dev0、PEFT 0.19.1）。Transformers 精确 commit 和附加依赖见 `config/qwen35_validation_requirements.txt`。DGL 1.1.3+cu121、NumPy 1.26.4 和 pytest 安装在本 worktree `.runtime`；未升级原 PointerCAD 环境。NumPy pin 是为了保持既有 Native pack reader API。

```bash
# 在已有 GPU 的当前 CCI；不会提交 ACP job。
scripts/run_qwen35_validation.sh \
  --checkpoint outputs/qwen35-validation/source-step-00062502.pt \
  --fp32-reference outputs/qwen35-validation/run-qU4bpy/results.json
scripts/run_qwen35_validation.sh --phase vision --vision-lora
scripts/run_qwen35_validation.sh --phase decode \
  --qwen35-checkpoint outputs/qwen35-validation/run-8u92HP/qwen35-smoke-step3.pt
```

去掉 `--fp32-reference` 可在独占显存时重做 FP32 control。每次调用在 `outputs/qwen35-validation/run-*` 保存完整 stdout/stderr、阶段时间与 JSON，包括失败调用。CPU 最终回归 **18 passed**；旧 Qwen2.5 processor 的 opt-in suite 在单独一次回归中有 6 项因未设置旧 processor 路径而 skip，不计为通过。

证据：`acceptance.json`（完整主路径）、`vision-lora.json`（精确 attention-only vision adapters）、`fp32-cache-control.json`（严格缓存对照）、`checkpoint-reload.json`、`decode-heads.json`（新格式推理回读及实际 task-head 输出对照）。原始完整日志路径写在各 receipt 的 `artifact_directory`。

## 完整变更文件清单

| 文件 | 内容 |
|---|---|
| `.gitignore` | 忽略独立 `.runtime` |
| `config/qwen35_bplus_backbone.json` | 新 Backbone 集成配置 |
| `config/qwen35_validation_requirements.txt` | 实测依赖版本 |
| `models/crs_pointercad/backbone_qwen35.py` | loader、LoRA、mRoPE、FP32 recurrent cache、heads import、checkpoint API |
| `models/crs_pointercad/model.py` | 小接口 dispatch、视觉处理与配置 |
| `models/crs_pointercad/sequence.py` | processor 专属 chat template kwargs |
| `scripts/infer_pointer_v06.py` | 新 checkpoint 格式和 processor 分发 |
| `scripts/run_qwen35_validation.sh` | 独立日志的有界单 GPU 入口 |
| `scripts/validate_qwen35_backbone.py` | 完整模型验收/对照脚本 |
| `tests/test_qwen35_backbone.py` | 混合缓存、位置、padding、视觉梯度与旧格式拒绝回归 |
| `docs/backbone/qwen35/INTEGRATION.md` | 本报告和跨 Session API |
| `docs/backbone/qwen35/acceptance.json` | 主路径证据 |
| `docs/backbone/qwen35/vision-lora.json` | 视觉梯度证据 |
| `docs/backbone/qwen35/fp32-cache-control.json` | FP32 数值对照 |
| `docs/backbone/qwen35/checkpoint-reload.json` | 正式推理 loader 回读证据 |
| `docs/backbone/qwen35/decode-heads.json` | heads/cache/数值/指针/真实 CAD 动作证据 |
