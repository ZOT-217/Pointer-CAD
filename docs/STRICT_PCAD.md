# Current strict PCAD contract

代码权威：`pcad_extended/grammar.py`、`numeric.py`、`normalization.py`、`runtime.py`、`producer.py`。此文替代 pre-strict v1.1、1172 vocabulary 和旧 datum/PlaneChoice 文档。

- 12 个操作，96 labels + 1024 shared numeric bins，总 vocabulary 1120。NURBS degree 用 `<deg1>`…`<deg7>`；不是额外数值词表。
- 五类候选库：EDGE / FACE（真实 B-Rep 实体）、BODY（构造体）、PROFILE（已提交轮廓）、SKETCH_REFERENCE（已提交 Sketch 引用几何）。没有 WorldDatum 或 ResolvedGeometry 候选库。
- Sketch PlaneChoice 只有 `pface` 或直接参数 `cplane`。WorldDatum 和源 SketchReference plane 降为显式平面参数，不产生该处 Pointer feedback。其他操作可按现有 grammar 用 `pref`。
- `cref` 记录引用几何及 roles，整个 Sketch 成功提交后才可供后续动作引用。Sketch 直接坐标和既定归一化不变。
- 五类 Pointer 共享 128D scoring head，选中的真实 candidate embedding 通过 feedback projection 进入后续自回归上下文。沿用当前选择语义，不加额外 no-repeat/incidence 限制。
- 模型是单个 1120-way Label/Value head 加一个 Pointer head；不是分别建立 label 和 numeric value 网络。Value CE 与 sigmoid Pointer objective 见 `model.py`。
- 上游 Pipeline `crs/pruning.py` 由依赖图裁剪无关分支；下游 `admission.py` 检查 active bodies 与声明结果一致；`<em>` 结束并返回当前 active bodies。不预测独立的最终 result-body selection。CRS 的 source result_bodies 仍用于生产剪枝，不是新增模型目标。
- 监督的 source-state Native/候选认证不等于量化 token 连续执行成功。现有重建缺陷见 KNOWN_ISSUES.md；不要将拟议修复写成已接受规范。
