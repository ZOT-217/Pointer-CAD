Codex 任务交接：严格实现 PCAD Extended v1（不要自行重新设计）
先完整读取同目录附件：`PCAD_Extended_V1_Representation_Spec_FINAL.md`。该文件是唯一的模型表征规范。
本轮目标
在用户自己的 CCI + AFS 工作区，尽量复用现有可工作的 Pointer-CAD/CRS/Native/Mixed500K pipeline，落地：
1. 新的两头模型 Representation（Label/Value 分类头 + 一个 Pointer query head）。
2. 统一 <pe> / <pd> 语义、1024 shared numeric bins、直接生成的非 Snap Sketch 几何。
3. 12 类操作的 Encoder/Decoder/Action IR/Executor 完整小样本闭环。
4. 新的 Global + Local Sketch Normalize、Normalized Native & Supervision 本地小批量产出。
5. 后续由用户手动启动的 ACP 64 CPU shard scripts/manifests；不要自动启动。
强制遵循的设计约束
- Sketch 不允许任何 snapping：普通曲线点后面不出现 <pe>/<pd>；`<pd>` 只在 ReferenceChoice 表示“无指针，转直接参数定义”。在 <pd> 位置不运行 Pointer Head、不记录 Pointer Target、不附加 Candidate Feedback。
- <pe> 是单一 Pointer trigger。Grammar Slot 决定 Face/Edge/Body/Profile/SketchReference/union bank；真正选择后将实际 selected candidate embedding而非预测查询向量反馈给 Qwen。
- 不做 EDGE–FACE incidence 或 no-repeat masking；不建立 ResolvedGeometryBank。
- Sketch local absolute coords；10bit shared bins；NURBS degree 1–7，直接 knots/weights/control points；显式 <res> 最终 Body pointer list。
- 不做 r3/r4/旧 Numeric codec 兼容。CRS v0.7 只保留 Action IR/执行语义。
- 不加第三头、额外 loss、通用后处理/回滚/冻结/大规模 hashes/重复认证。
环境与资源边界
- 只使用 /mnt/afs/L202500475/ 用户本地工作树与独立的 /mnt/aoss/cad-mllm-stageone/derived/pcad-extended-v1/。
- 绝不触碰另一位博士的 /mnt/afs/260010167/、他的 CCI 训练、500K 图片+点云联合训练或其代码/日志/模型。
- AOSS 上正在运行的全来源 PointCloud 重生成独立进行，不介入、不等它、不复写它。
- 不直接发起 ACP 作业；准备好脚本、分片 manifest、输出路径和用户手动运行的 64CPU 命令。
执行顺序（最短路径）
A. Grammar-first： 将规格文件原样放进仓库 docs/pcad_extended_v1/REPRESENTATION_SPEC.md。根据它实现唯一 registry、12 个 parser productions 与数值量化。若具体 CRS runtime 发现和文档某处冲突，记录 precise field/variant 及过滤策略，不凭空加 token。

B. Small real-record pilot： 复用验证过的 CRS、Native sampling/reader、CandidateKeys，覆盖 12 类操作 + <pe>/<pd> + BODY/PROFILE/REFERENCE + <res>，验证 encode→decode→execute、坐标框一致及 Pointer feedback；再做少量 Qwen forward/backward。勿先生产 500K。

C. ACP-ready production： 以完整 Record 分 shard，优先重用可由 global affine transform 转换的已存在 Native samples；确有必要时再 OCC 采样。生产新的 token IDs、pointer bindings、positions、terminal supervision。输出本地 AFS shards 和新 AOSS derived 前缀，不碰旧数据。

D. Report： 最终交付代码 commit、明确仍不支持的 CRS variants、过滤计数、一个真实序列示例、一个手动 ACP 启动命令实例、局部单卡训练入口。不自行发起大规模 CPU/GPU 作业。
验收要点
- 任一有效样本：Visible Grammar + 实际 <pe> selections + 当前已提交 state 足以独立解析并执行；不得靠 GT 的 sidecar slot 或未来对象补答案。
- <pd> branch 一律不产生 Pointer event；任意 Sketch Point 一律没有 snap 机制。
- 语法所有特殊 labels 在文档唯一 inventory 中；Value 只有 1024 个共享 bin。
- Body/Profile/SketchReference 正确编码并反馈，旧 Body 可供 terminal 选择。
- 微型真实数据 Pilot 通过即可开始准备 ACP，不以昂贵数据验证阻塞训练。