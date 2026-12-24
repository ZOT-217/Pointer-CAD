# Pointer-CAD-Extended

这个仓库使用零件图片预测建模操作、参数和操作对象。只想读取程序、三维文件或图片，请先看 `CAD-MLLM-Pipeline` 的 README。

## 从新数据集准备图像训练

两个仓库放在同一目录，在本仓库根目录运行。使用已安装 CadQuery、PyTorch 和支持 Qwen3.5 的模型环境；`PCAD_PYTHON` 可指定解释器，`PCAD_CRS_SRC` 可指定数据仓库的 `src`。以下路径均为示例。`INDEX` 包含 `complete.json` 和 `train/val/test` 三份 `.jsonl.gz`；`DATA` 包含 `corpus/` 和 `pcad/`。不要使用旧交接 ZIP 的索引。

```bash
export DATA=/path/to/cad-data INDEX=/path/to/verified-index
export WORK=/mnt/afs/your-account/new-experiment MODEL=/mnt/afs/your-account/Qwen3.5-2B
bash scripts/run_pcad_rgb_point.sh -m pcad_extended.build.stage_release "$DATA" "$INDEX" "$WORK/data"
python scripts/prepare_image_run.py "$WORK/data" "$MODEL" "$WORK/settings"
export CAD_MLLM_AOSS_MIRROR="$WORK/settings/aoss"
export CAD_MLLM_LOCAL_ASSET_MAP="$WORK/settings/local-asset-map.json"
bash scripts/run_pcad_rgb_point.sh -m pcad_extended.training.preflight --config "$WORK/settings/config.json" --metadata-only
```

第一步将图片、训练标注和每一步的几何文件准备到新的本地目录，全量需要数百 GB 和大量小文件空间，不会改原始数据。需要点云时给第一步追加 `--with-points`；示例配置仍是纯图像。第二步生成四卡配置和启动检查样本，不启动训练。空的本地映射用于禁止训练时回退到桶读取。试跑索引只用于检查，不用于正式实验。

确认使用正式划分、预检通过并取得四卡资源后，保持上述环境变量，运行 `bash scripts/launch_pcad_rgb_point.sh "$WORK/settings/config.json" "$WORK/run"`。此命令会启动训练。模型结构见 [代码入口](CODE_READING_GUIDE.md)，限制见 [已知问题](KNOWN_ISSUES.md)。

## PCAD 训练曲线

正式训练由 rank 0 在原有 `metrics-*.jsonl` 旁写 `tensorboard/`。训练每步记录损失、梯度范数、学习率、吞吐、显存等。`val/fixed_monitor` 是固定动作位置的监测，`val/full` 是整套验证；两者都给真实前缀，不代表从空白生成的成功率。续训保留 checkpoint 所在步，丢弃其后被重跑的曲线。Smoke 和 benchmark 不写事件。

运行环境需要 TensorBoard（本机已验证 2.20.0）。启动脚本自动查找仓库同级的 `runtime/model/tensorboard/`，也可设置 `PCAD_TB_DEPS` 指向安装目录。远程训练需在执行账号准备上述依赖并使用新版代码。设 `PCAD_TENSORBOARD=0` 可关闭；缺少依赖时仍写 JSONL。

从模型仓库查看实时曲线，`RUN` 为训练输出绝对路径：

```bash
PYTHONPATH="${PYTHONPATH:-}:${PCAD_TB_DEPS:-$PWD/../runtime/model/tensorboard}" \
  bash scripts/run_pcad_rgb_point.sh -m tensorboard.main --logdir "$RUN/tensorboard" --host 127.0.0.1 --port 6006 --load_fast=false
```

旧实验可从同一个 run 的所有日志分段回填到新的事件目录。回填后按 Step 查看，事件时间是转换时间。

```bash
bash scripts/run_pcad_rgb_point.sh -m pcad_extended.training.monitor "$RUN" "$RUN/tensorboard-recovered"
```
