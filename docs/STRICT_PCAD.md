# Current strict PCAD contract

直接实现：[语法](../src/pcad_extended/representation/grammar.py)、[数值编码](../src/pcad_extended/representation/numeric.py)、[坐标归一化](../src/pcad_extended/representation/normalization.py)、[执行状态](../src/pcad_extended/execution/state.py)、[监督编译](../src/pcad_extended/build/compile.py)。本文替代旧版 1172 词表及旧平面表示说明。

- 12 个操作，96 labels + 1024 shared numeric bins，总 vocabulary 1120。NURBS degree 用 `<deg1>`…`<deg7>`；不是额外数值词表。
- 五类候选库：EDGE / FACE（真实 B-Rep 实体）、BODY（构造体）、PROFILE（已提交轮廓）、SKETCH_REFERENCE（已提交 Sketch 引用几何）。没有 WorldDatum 或 ResolvedGeometry 候选库。
- 当前监督 contract 为 `strict-sketch-frame-v3-angle-codebook`；旧 `strict-sketch-frame-v2` 和 `strict-typed-frame-20261107` 的监督与 checkpoint 不可直接用于当前数值语义。词表和模型 head 尺寸不变。
- Sketch PlaneChoice 只有 `pface` 或直接参数 `cplane`。WorldDatum 和源 SketchReference plane 降为显式平面参数，不产生该处 Pointer feedback。其他操作可按现有 grammar 用 `pref`。
- `cref` 记录引用几何及 roles，整个 Sketch 成功提交后才可供后续动作引用。Sketch 直接坐标和既定归一化不变。
- 五类 Pointer 共享 128D scoring head，选中的真实 candidate embedding 通过 feedback projection 进入后续自回归上下文。沿用当前选择语义，不加额外 no-repeat/incidence 限制。
- 模型是单个 1120-way Label/Value head 加一个 Pointer head；不是分别建立 label 和 numeric value 网络。Value CE 与 sigmoid Pointer objective 见 `model.py`。
- 上游 Pipeline `crs/pruning.py` 由依赖图裁剪无关分支；下游 `admission.py` 检查 active bodies 与声明结果一致；`<em>` 结束并返回当前 active bodies。不预测独立的最终 result-body selection。CRS 的 source result_bodies 仍用于生产剪枝，不是新增模型目标。
- 监督的 source-state Native/候选认证不等于量化 token 连续执行成功。现有重建缺陷见 KNOWN_ISSUES.md；不要将拟议修复写成已接受规范。

## Sketch frame v2（已批准并实现）

```text
ss cplane origin_xyz normal_xyz x_axis_xyz scale profiles references es
ss pface[FACE pointer] direction origin_a origin_b offset rotation scale profiles references es
```

`cplane` 直接定义实际草图 frame：origin 是实际原点，normal 决定 Z，x_axis 经正交化确定 X，Y=Z×X；不再携带 direction、第二套 origin 或 rotation。`scale` 仍用于局部轮廓尺寸，不是 frame offset。WorldDatum/源 SketchReference 等既有直接分支输出实际 transform，而不是重复传输其参考平面。

`pface` 保留真实 FACE 引用和 feedback。placement 保存 direction、原点的两个既定世界坐标分量、signed normal offset、rotation。offset 沿 direction 确定的单位法向 n 定义为 `dot(n, sketch_origin - support_origin)`，范围[-2,2]，复用1024共享bins且0精确可表示，越界拒绝。第三个坐标由偏移后的平面方程 `dot(n, origin)=dot(n, support_origin)+offset` 解出；不是将两个已记录坐标再平移一次。支持正负偏移与斜面。

实现树在 plane 后有 placement 字段：cplane 必须为空记录（不输出任何 token），pface 为上述定位字段。分支由既有 cplane/pface 标签决定，不添加标签或重复 pointer token。cplane 比旧版少4个token，pface 多1个数值token。

本轮完整精度真实样本重建通过不等于所有量化历史已通过。audit-060 实际新量化回放仍存在历史FACE key与实时候选身份不一致。旧生产物保持不变；重新使用模型仓库生产/训练前需新监督build与对应contract，不能改旧索引的标记冒充兼容。

## Revolve 双侧角度

`<two>` 的 first/second angle 相对草图沿各自侧方向定义；正值走默认侧、负值反转该侧。CRS 重建器将其转换成右手旋转端点 `(-first, +second)`，因此90°/45°扫过135°。Encoder 与 Lowerer 原样传递角度，不再额外转符号；token、1024 bins 和单侧/对称语义不变。这修正了旧执行器将第二侧也取负的行为。旧双侧数据若按共同坐标端点编写，其几何解释会变化，不能声称兼容；当前 CQ recorder 只生成单侧。已发布数据未修改。

## Angle codebook v3（已批准）

仍使用1024 numeric tokens，非角度槽位保留原网格。角度槽位使用1023个单调、互异的规范值，bin1023解码为零别名，encoder从不输出该别名。

- Revolve/Transform/twist：正侧0/90/180/270/360°各段128/128/128/127区间，负侧镜像；canonical bin0…1022覆盖−360…360°，零为bin511。最大舍入误差90/127/2≈0.354331°。
- Taper：正侧0/45/90°两段256/255区间，负侧镜像；零bin511；最大误差45/255/2≈0.0882353°。
- Sketch rotation / arc sweep / ellipse start：0/90/180/270/360°四段256/255/255/256区间；零bin0，360°为bin1022；最大误差90/255/2≈0.176471°。0°和360°不合并。
- 取最近码本值；恰在中点时，有符号角朝远离零方向，非负角朝180°方向。signed码本精确保持正负对称。bin编号单调性仅指规范bin0…1022，别名不参加编码。
- NURBS degree仍为离散label；零alias不涉及非角度槽位。未添加pointer mask或新grammar token。

关键角精确不等于任意关系无损：359.9°仍可落到360°，.1°仍可落到0；坐标、尺度、相切和临界厚度问题未由本次解决。所有新supervision/build/checkpoint使用当前CONTRACT；旧发布数据不改写、不改标记冒充兼容。既有membership、record和checkpoint入口依CONTRACT拒绝旧产物；直接调用裸token执行API的调用方仍须自己提供与当前版本对应的数据。

Sketch normalization `sketch-arc-bounds-v2` encloses a circular profile arc using its swept interval in sketch XY. A short arc can have a center well outside the profile. The numeric vocabulary and decoder use the same v3 contract. Use one normalization revision per supervision build. Older unversioned v3 data uses the full supporting circle. The training checkpoint pins the executed Python producer and the split index fingerprints for resume.

## Image conditioning: `entity_prefix=true`

This optional model input does not change the strict target grammar or the stored build. `conditioning/inputs.py` uses a shared foreground crop for the eight views. `conditioning/history.py` reads only committed actions, preserving the selection order and roles. `networks/entity_prefix.py` inserts their summaries and objects, then the active B-Rep and trailing consecutive sketches, before the state slot. Historical entities remain addressable in the five pointer banks. `networks/spatial.py` adds descriptors computed from existing Native data. The training reader and live rollout build the same prefix from GT and successfully executed predictions respectively. Use a fresh base model for this architecture; legacy checkpoints default to their original prefix.
