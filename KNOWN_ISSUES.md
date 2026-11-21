# Known issues

1. **2026-11-09 token reconstruction audit 未解决。** `../audit/pcad-token-reconstruction-20261109/REPORT.md` 与 `REMEDIATION.md` 保留；`../experiment/strict-label-replay-probe-20261109/REPORT.md`、`ATTRIBUTION.md` 是补充证据。诊断集 Core 101 与 additional 8 条中，source reconstruction 通过，saved-token 连续执行分别失败 48/101 和 5/8。这不是代表性总体统计，也不是模型 free-running 成功率。
2. **Sketch frame v2 已修复完整精度 offset 丢失。** 用户批准 cplane 直接定义实际frame；pface 保留引用并新增 signed offset，contract=`strict-sketch-frame-v2`。真实 audit-060 连续完整精度重建返回5个有效实体，双向差集体积为0；该样本新量化回放在0-based step4仍将历史顶面key绑定到侧面，不能声明完整量化重建已修好。详情 `../audit/current-code-review/sketch-frame-verification.json`。1024 endpoint grids 对旋转/约束/Chamfer 的扰动及 CandidateKey 漂移仍待解决；未实施 numeric anchors 或自动 bank reassociation。
3. Point-cloud embedding 将由用户人工审阅。本次只提供真实代码路径和 shape，不诊断或更改 encoder/fusion。`build_model` 使用 Utonia feature_dim=972；不能把通用 from_example 的动态推断描述成当前建模路径。
4. 现有全量验证 loss/token/pointer 指标不证明 free-running CAD 执行或几何 fidelity。2026-11-09 的 CPU checkpoint/inference tests 也不等于 GPU rollout 验证。
5. 内部 AOSS 已发布不代表公共 Hugging Face release 完成。参见 Pipeline/DATA_RELEASE.md。
6. CQ/CE 的旧 B+ overlay 使用 2ebbb67 的 certified trajectory/provenance identity 和 json_path association；af58b1b6 的原始 Path-byte identity 仍在 Git 历史。两者不是合并成新规则。严格 PCAD 不调用该 B+ overlay 编译器；如果要重启旧 B+ 生产，先审阅该历史差异。
