# Known issues

1. **2026-11-09 token reconstruction audit 未解决。** `../audit/pcad-token-reconstruction-20261109/REPORT.md` 与 `REMEDIATION.md` 保留；`../experiment/strict-label-replay-probe-20261109/REPORT.md`、`ATTRIBUTION.md` 是补充证据。诊断集 Core 101 与 additional 8 条中，source reconstruction 通过，saved-token 连续执行分别失败 48/101 和 5/8。这不是代表性总体统计，也不是模型 free-running 成功率。
2. Sketch 法向 offset 丢失已用真实 audit-060 样本在当前代码复现：完整精度解码仍错移 +1 mm。`geometry.encode_cs` 现已增加拒绝非共面原点的检查（模型坐标法向距离 >1e-10），阻止静默生产错误监督；这只是防错，不是支持 offset 的完整修复。保留 FACE 引用需要新增 offset 数值字段，等待用户批准语法变更。其余问题包括 1024 endpoint grids 对旋转/约束/Chamfer 的扰动、重建状态中的 CandidateKey 局部序号漂移。文档中 offset lowering / numeric anchors / bank reassociation 都只是方案，未获本任务授权实施。
3. Point-cloud embedding 将由用户人工审阅。本次只提供真实代码路径和 shape，不诊断或更改 encoder/fusion。`build_model` 使用 Utonia feature_dim=972；不能把通用 from_example 的动态推断描述成当前建模路径。
4. 现有全量验证 loss/token/pointer 指标不证明 free-running CAD 执行或几何 fidelity。2026-11-09 的 CPU checkpoint/inference tests 也不等于 GPU rollout 验证。
5. 内部 AOSS 已发布不代表公共 Hugging Face release 完成。参见 Pipeline/DATA_RELEASE.md。
6. CQ/CE 的旧 B+ overlay 使用 2ebbb67 的 certified trajectory/provenance identity 和 json_path association；af58b1b6 的原始 Path-byte identity 仍在 Git 历史。两者不是合并成新规则。严格 PCAD 不调用该 B+ overlay 编译器；如果要重启旧 B+ 生产，先审阅该历史差异。
