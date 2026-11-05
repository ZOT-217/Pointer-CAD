CAD-MLLM Stage One — Pointer-CAD Extended v1
冻结设计规范：模型输出、几何候选、12 类操作语法、编解码与 Mixed500K 派生数据
Status: Design Freeze / Codex implementation contract · 2026-11-05
Audience: CAD-MLLM execution Codex session
Scope: Qwen3.5-2B；Pointer-CAD v1 风格 two-head autoregressive CAD；CRS v0.7-draft 的 12 类已支持操作；新归一化 Native + Mixed500K supervision。
Source priority: 本文明确决策 > 旧聊天中的 r3/r4 草案；CRS v0.7 runtime 对执行语义有最终解释权；Pointer-CAD v1 作为已训练验证的建模参考。本文是设计规格，不代表代码或数据已经完成重建。
用户最后修订（必须执行）：取消一切 Sketch 吸附（snapping）机制；允许 <pd> 作为明确表示“不采用 Pointer、进入直接定义分支”的占位。 <pd> 绝不能表示尝试将点吸附到已有边、点或面。

0. 冻结原则与边界
1. 两头不变： 一个 Label/Value categorical head（短 Grammar 标签 + 1024 个离散数值类别）；一个 128D Pointer query head。无独立 scalar/count/num-role head，无按实体类型分开的 Pointer head。
2. 三个输出语义： Grammar Label，量化 Value，实体 Pointer。只有真正的实体选择触发 Pointer head；内部 ID 永远不由模型预测。
3. 统一 Pointer 语法： <pe> 表示选择已提交的现有几何；在必须区分“引用 vs 直接定义”的 ReferenceChoice 位置，`<pd>` 表示本字段无 Pointer，下一步直接生成参数。`<pd>` 不触发 Pointer head、无 CandidateKey 和 Pointer loss。普通 Sketch 曲线点不允许出现 <pe>/<pd> 吸附标签。
4. 不增加几何选择捷径： 不限制“选中 EDGE 后只能选 incident FACE”，不禁止同 Action/列表重复选 Pointer；Parser/Executor 仍可依语义拒绝非法动作。语法槽限定基础几何类别（例如 Fillet 只能选 EDGE）保留。
5. 选中后反馈实际 candidate embedding（而不是模型预测的 query）。训练用 GT committed-prefix candidate；推理用实际选中的 candidate。候选不可包含将来产生的对象。
6. 几何编码： FACE 32×32 UV CNN + GNN；EDGE 32-point curve CNN + graph context；BODY 由对应 FACE/GNN 表征 readout；PROFILE 由 Curve CNN + Loop/Profile aggregation；SKETCH_REFERENCE 由 Curve CNN 或小型 typed parameter MLP。统一到 128D。
7. 没有 ResolvedGeometry Bank： 直接的 Plane/Axis/Curve 参数每次按需重新生成；Recorder 在 CRS 级别按原规则去重。已经声明的 SketchReference、历史 BODY/PROFILE 和现有 B-Rep FACE/EDGE 可引用。不可使用完成文档的根级 selections 填充未来候选。
8. 归一化： 全模型 Global isotropic normalization + 每个 Sketch 的 Local normalization；坐标从该 Sketch 的绝对局部坐标预测，禁止 predictive delta、asinh/log、UINT、预测 Knot gap/multiplicity。共享 1024 bins。
9. NURBS： degree 1–7；逐控制点、逐 Knot、逐 Weight；列表终止 token，不预测数量；单位权重用 <uw>；非周期直接生成；其他不支持/失效的 whole record 过滤。
10. 最终实体选择： 成功提交全部 Action 后生成 <res> P(BODY)+ <end> <em>，允许选择已提交历史 BODY 版本。禁止使用“全部 active bodies”来代替 GT 结果根。
11. CRS v0.7 语义保留；不要兼容旧模型表征。 不保留 r3/r4 Encoder/Decoder API、旧 head/checkpoint migration 和兼容格式。新 Parser 直接产出执行器所需的 Action IR；Recorder 负责 CRS IDs、Body DAG、selections、final result。
12. 运行环境隔离： 开发只用用户本地 CCI/AFS 与新的 AOSS derived-data 路径。博士 CCI/AFS 上的 500K 训练工作不可触碰；AOSS 的 all-source PointCloud 再生产不可触碰、不可等待。ACP 64-CPU jobs 只准备脚本，用户手动发起。
0.1 本规范中的“确定”与“实现落点”
- 确定： 模型架构、Pointer 语义、no-snap、数值类别、直接/引用分支、12 类操作字段顺序、终止协议、主要默认值、哪些数据过滤。
- 实现落点（不得自行改变设计）： 取 CRS 已验证执行代码中的明确字段枚举/数值约束，确定性生成 Action IR；若某个字段根本不能按本文编码，标为 unsupported_variant 并过滤该整条 Record，而不是增加任意通用逃逸语法。
- 非主张： 不是保证新 10-bit code 可无损重建全部原始实体；不是声称所有 12 类 operation 的全部理论变体在训练数据中有覆盖。
1. 语义层次与时序
Certified CRS record + source RGB + existing certified Native
       │                   (training only)
       ├── canonical global/local normalization
       ├── per-prefix geometry candidates (committed actions only)
       └── encode action -> token IDs + pointer bindings
                                   │
8-view RGB + S_t Native/B-Rep + previous command context
                       Qwen3.5-2B
                           │
               ┌───────────┴───────────┐
               │                       │
      Label/Value head          Pointer query head
       grammar / 10bit          128D (on `<pe>`)
               └───────────┬───────────┘
                           │
         grammar parser + quantized values + selected candidates
                           │
                 Action IR / CRS executor
                           │
                      commit S_(t+1)
                           │
        regenerate/transform Native + refresh candidate banks
                           │
                  next action, or `<res>`
模型不输出完整 crs.json。完整模型程序是 token stream + 在每个 <pe> 处实际选中的候选身份 + 执行后状态。仅保存 ['<pe>', ...] 的纯文本不能独立恢复所选 BODY/EDGE；必须同时保存 Pointer 绑定或 replay 可获得的执行状态。
1.1 保留的 Registry 与候选池
- FACE：当前可引用 B-Rep faces，包含其真实几何与 owner。WorldDatum 作为固定 PLANE 候选，未必是实际 B-Rep FACE。
- EDGE：当前可引用 B-Rep edges。
- BODY：所有截至当前已提交、可恢复的历史 Body 节点（包含旧版本，特别用于 branch / terminal result）。
- PROFILE：已提交 Sketch 中的 Profiles。
- SKETCH_REFERENCE：此前 Sketch 明确创建的可引用几何（曲线、点等），用途 role 可做类别检查。
- 没有 RESOLVED_GEOMETRY 持久 Bank。直接定义只在该 Action 产生数值参数。根级 CRS selection 的相同值去重，不意味着其值是历史引用。
底层 5 类 registry 可以分开维护，但用户只看到一个 <pe>。每个 Grammar slot 从一个或多个 registry 组装当下合法的基础几何类型候选；联合候选可包含不同来源，统一 128D score。不使用 GT 选择候选来源、不提前预装未来对象。
2. 完整 Model Vocabulary（除 1024 个数值类之外）
命名规则： 所有离散语法/枚举 token 必须是 <lowercase_short_alias>；1024 数值类在实现中可命名 BIN_0 ... BIN_1023，不需要被 <...> 包裹，也没有 <nv>/`NUM_*` 等前缀。元语法中的 Q、`P(BODY)`、`Seq+` 不是模型 token。
Group	Labels	用途
Operations	<ss> <se> <sr> <sw> <slo> <sm> <sh> <sf> <sc> <sb> <st> <spl>	12 个 CAD Action
Structure / terminal	<sp> <sl> <ref> <end> <es> <res> <em>	Profile、Loop、SketchReference declaration、列表结束、Action 结束、结果选择、程序结束
Pointer	<pe> <pd>	选现有候选 / 此处不使用 Pointer、进入直接定义分支
Sketch/3D geometry	<ln> <arc> <cir> <ell> <ear> <nu> <pl> <pt> <axis> <plane>	曲线族、点、显式轴、显式平面
NURBS	<kn> <uw> <w>	knots 开始、全单位权重、显式权重开始
Axes and winding	<xp> <xn> <yp> <yn> <zp> <zn> <cw> <ccw>	六轴方向 / 绕行方向
Boolean/modes	<new> <join> <cut> <int> <yes> <no> <raw>	形体合并、布尔值、非默认 cleanup
Start/extent	<base> <offset> <from> <one> <two> <sym> <dist> <thru> <to> <pos> <neg> <both>	Sketch-based feature 的起点/范围/方向
Extent extras	<tap> <tw> <ang> <ch>	拔模参数、扭转、角度 extent、ToEntity 链式标记
Chamfer/Boolean	<eq> <td> <tol> <glue>	等距/双距倒角，可选容差/Union glue
Transform	<move> <rot>	平移 / 旋转
Sweep/Loft	<perp> <para> <right> <round> <trf> <ruled> <smooth> <rev>	Sweep orientation、transition、Loft 插值、Path segment 反向
Shell/Split	<sharp> <rounded> <top> <bottom> <all>	Shell 型式、Split 保留侧
SketchReference roles	<con> <fi> <proj>	construction / feature_input / projected


不要增加： <sx>（曲线类型 token 已经标识开始）、`<lv>/<av>/<iv>/<sv>`、`<bo>/<dr>/<or>` 与紧跟枚举值的重复字段标签、`PTR_EDGE/...`、`UINT/UINT_END`、`NUM_*`、`ANGLE_TURNS`、`LOOP_DELTA`、`TEXT` 任意开放字符串、各种角色专用 END、<`snap`>。若 CRS 的开放字符串值没有可定义的有限映射，过滤对应 Record。
2.1 <pd> 的唯一职责
<pd> 的精确定义：在当前语法字段是 ReferenceChoice 时，显式声明 pointer_present = false。其后必须接该字段允许的直接几何 production，例如：
PlaneRef: <pe>                    # Pointer head selects PLANE candidate
       |  <pd> <plane> ...        # No pointer event; direct Plane parameters
AxisRef : <pe>                    # Pointer head selects AXIS candidate
       |  <pd> <axis>  ...        # No pointer event; direct Axis parameters
<pd> 不是“输出一个空候选”、不是 GT 指针失败 fallback、不是几何 snapping/no-snapping 标签，更不应出现在 Line/Arc/NURBS 曲线控制点后面。正常非引用的数值字段（radius、thickness 等）也不用 <pd>。`<pd>` 只承担一次真正的 ReferenceChoice 分支选择，不应遍历式给每个字段插入。
3. 形式化 Grammar 元记号
Q[slot]       one 10-bit categorical value; inverse quantization determined by slot
Q2[slot]      exactly 2 Q values, e.g. u,v
Q3[slot]      exactly 3 Q values, e.g. x,y,z
P(K)          literal `<pe>` plus PointerHead event over C_K(S_t)
D(G)          literal `<pd>` then direct geometry production G
Seq*(X)       zero or more X items, terminated by one `<end>`
Seq+(X)       one or more X items, terminated by one `<end>`
[X]           optional X, permitted only if the next token uniquely signals presence
A | B         disjoint, tagged alternatives
重要规则：
- 内层和外层变长列表各有自己的 <end>，利用上下文/解析栈配对；不预测 Count、内部 numeric IDs。
- 固定长度数值按位置读取，多个 Q 连续不需要标记。
- 可选数值字段只能由 <tol>、`<tw>`、`<tap>` 等明确前缀引入；不得依赖 GT JSON 才知道下一枚数值属于哪个字段。
- 默认清理模式为 UnifySameDomain；只在需要 PreserveGeneratedTopology 时输出 <raw>。默认布尔 false（特定字段见下面 production）。
- 与旧 Pointer-CAD v1 不同，禁止 Sketch points 的 <pe>/<pd> endpoint snapping、point-to-edge、midpoint snapping。
3.1 数值标记与 Pointer 标记的 loss 行为
<pe> 是 categorical label，同时触发一个 128D Pointer query；其监督包括 categorical CE + candidate selection loss。`<pd>` 仅 categorical CE，无 Pointer query / target / candidate feedback；后续参数遵循直接几何语法。其他 grammar/Q 值也只有 categorical CE。
4. 数值与归一化契约
4.1 全局 / 局部两级变换（源于 DeepCAD / Pointer-CAD，不是本工作创新）
Global: 从完整原始 CAD 的统一参考几何计算 c（平移）与 s>0（等比例尺度），所有 Action 的空间参数及 所有 Prefix Native 必须统一解释在同一个 global-normalized frame：
p_global = s*(p_source-c)
length_global = s*length_source
translation_global = s*translation_source
normal_global = normal_source
angle_global = angle_source
对执行产生的 B-Rep 及 Native 进行相同全局变换，不能为每个 Action/Body 独立缩放。旧 CRS 保持原单位米；新 derived model dataset 使用无量纲 normalized frame。逆变换可存于 off-model sidecar 用于检查/可选恢复绝对物理尺寸，不得作为 GT 未来信息注入模型输入。

Local Sketch: 参考 Pointer-CAD v1 的 Sketch.normalize()，将每个 Sketch 的曲线坐标表示为同一张 Sketch Plane 上的绝对、局部有界坐标，并将逆变换写入 Sketch CS 的位置/方向/scale。`Sketch` 与全局 Normalized State 相互作用：

p_global = o_on_plane + scale*(u*U(theta)+v*V(theta))。
- u,v 是直接量化的绝对 Sketch-local coordinates；无 predictive delta、无吸附。
- o_on_plane 来自平面候选/直接几何加上局部原点偏移；`U,V` 是与平面绑定的确定性正交基，`theta` 为额外平面内旋转。
- Sketch 的 Local normalization 不应用到整个 B-Rep Native。后续实体均处于统一的 global frame。
- 原始 RGB、PointCloud 保持只读；规范化后前缀与原图的坐标/相机方向对应性须在少量样本确认。全来源点云重生成与本任务相互独立。
4.2 1024 shared bins 与量化函数
对于非负或非零中心范围 [a,b]：
q = round((x-a)/(b-a)*1023)
x_hat = a + (b-a)*q/1023
不允许 silent clipping。 编译时超范围、NaN/Inf、无法执行的量化结果使该 整个 CAD record 被过滤，并记录一个 reason。自由推理时所有 q 本就在数值域内，不合法参数由 Parser/Executor 判失败。

Signed zero: 1024 是偶数，严格对称 1024 点等距网格没有精确的 0。CAD 基准面/原点必须精确保零；对对称范围 [-R,R] 使用以下仅两段线性、没有额外类别/网络的规则：
if x < 0: q = 512 + round(512*x/R)   # 0..511
else:     q = 512 + round(511*x/R)   # 512..1023

if q <= 512: x_hat = (q-512)*R/512
else:        x_hat = (q-512)*R/511
因此 q=512 正好表示零，±R 仍可表达。除这一格点对齐外不得再追加复杂数值映射。零向量方向、零半径等语义不合法值仍由操作约束判定。Degree 1..7 使用 q=degree−1 的离散值映射（不使用普通连续量化公式）。
Slot 名	固定域 / 编码	适用参数
uv	[0,1]	Local Sketch 曲线坐标
cs_origin	[-1,1], zero-centered	Sketch CS 在选定全局坐标轴投影上的两个原点坐标（不同于 Local UV）
rot	[0,2π]	Sketch CS 平面内旋转角，等价于 v1 的 0–360°
pos	[-1,1], zero-centered	三维原点、位置、Plane/Axis point
dir	[-1,1], zero-centered	单位方向向量分量，解码后归一化且检查非零
len	[0,2]	正长度、直径/半径、Extrude 距离、Shell/Chamfer/Fillet 尺寸
disp	[-2,2], zero-centered	Offset、Transform 平移、正负有向位移
scale	[0,2]	Sketch local-scale，必须 >0
angle	[-2π,2π], zero-centered	Revolve angle、Transform rotation、Twist；必要时取 CRS 更窄合法范围
sweep	[0,2π]	2D/3D Arc 扫掠幅值（方向另由 <cw>/<ccw>）
taper	[-π/2,π/2], zero-centered	Extrude taper；接近退化范围时 reject
knot	[0,1]	展开 Knot Vector，含重复项
weight	[0,1]	权重先除以最大值；解码后全部严格 >0
degree	q=0..6 ↔ degree=1..7	NURBS degree，其他 bins 非法
flag	只用 <yes>/<no> 标签	布尔字段不使用数值 bin


当前只承诺以上固定域。对于实际 CRS 角色无法映射到这些槽的 uncommon variant，报告 unsupported-parameter 并过滤 Record；不要增加新的 log/asinh/UINT。正长度与位移等有不同固定范围，但共享同一组 1024 输出类，角色由语法字段决定，无重复 role token。
4.3 量化误差边界与输入语义
- 本模型以 normalized shape / topology 为第一目标，不保证原始物理尺寸的精确恢复。不要在代码中假装归一化输出仍使用原始米单位。
- 编译时依具体几何类型检查最小语义有效性：Sketch 闭合、NURBS 合法、局部 Scale>0、非零 Axis/Plane normal 等。无需全量 OCC replay。
- 固定 bin 解码不能自行把无效点移动/吸附到某条已有 EDGE；不允许数值后处理时偷偷使用 GT 约束。
5. Reference、Sketch CS、Curve 和 NURBS productions
5.1 Slot-based Pointer 候选定义
Grammar Slot	当前提交态中的候选集合	Bind 回 CRS/Action IR
PLANE	固定三张 WorldDatum + 当前可引用 B-Rep planar/nonplanar FACE + 已提交的 planar SketchReferences（如可用）	Datum / Body / SketchReference SelectionUse；若 FACE 不是合法平面由 Executor 失败，不用 GT 提前筛选
BODY	所有已提交可引用历史 BODY 节点	BodyRef（含历史版本）
PROFILE	已提交 Sketch Profiles	ProfileRef / profile ID，由 Recorder 内部映射
FACE	当前可引用 B-Rep FACE 候选	body-owned SelectionUse；不做上一个 EDGE incidence 限制
EDGE	当前可引用 B-Rep EDGE 候选	body-owned SelectionUse；不做 no-repeat 限制
AXIS	已提交线性 SketchReference + 类型兼容的现有 B-Rep EDGE；必要的固定 WorldAxis 可走直接生成分支	Line3D SelectionUse；不引入通用 ResolvedGeometryBank
PATH	已提交的可用 SketchReference Curve + 类型兼容 B-Rep EDGE	PathSegment SelectionUse，并保留源身份
ENTITY	已提交的 Geometry 型别与 CRS ToEntity field 兼容的候选	SelectionUse；与 GT 操作无关的候选不得事先按“正确性”过滤
PROJECT_SOURCE	已提交、可投影的现有几何	Sketch projected source SelectionUse
RESULT_BODY	所有已提交历史 BODY	Terminal result_bodies，可选择过去的非最新 Body


类型筛选 vs 正确性 mask： 只按 Grammar 的基础实体类型及几何类约束构造 bank；不对候选施加 EDGE–FACE 关联、最近邻、当前已选、GT owner 之类的预测捷径。对于 PLANE 中不合法的非平面 FACE，允许自然执行失败，也不允许使用 GT 标记偷筛。
5.2 ReferenceChoice 与显式几何
PlaneChoice   ::= P(PLANE) | D(DirectPlane)
AxisChoice    ::= P(AXIS)  | D(DirectAxis) | WorldAxis
EntityChoice  ::= P(ENTITY) | D(DirectPlane)    ; only if this operation supports direct Plane3D
WorldAxis     ::= '<xp>' | '<xn>' | '<yp>' | '<yn>' | '<zp>' | '<zn>'
DirectPlane   ::= '<plane>' Q3[pos] Q3[dir] Q3[dir]  ; origin + normal + x-axis hint
DirectAxis    ::= '<axis>'  Q3[pos] Q3[dir]          ; point + nonzero direction
DirectPoint   ::= '<pt>'    Q3[pos]
对于 DirectPlane，Decoder 将 x-axis hint 正交投影到 normal 所在切平面，归一化后取 y=normal×x；退化 hints 直接判非法，不另加模型修正机制。这样可恢复 Sketch reference plane 的完整定向 Frame3D，而不是仅有一个数学上的无方向无限平面；Mirror/Split 也可使用同一 production。若源 Plane 的方向信息量化后不可恢复，过滤该 record。

WorldAxis 是通过原点的全局方向直线，不含新的独立 Reference ID。普通 DirectAxis 可以在内部创建 Line3D(start, start+unit_direction) 表达无限轴方向；具体转换遵循实际执行器的 Axis 使用语义。

D(G) 表示实际 tokens <pd> + 直接 Geometry G。不允许将 D(Plane) 记成一次 Pointer target。例如：
<ss> <pd> <plane> qx qy qz qnx qny qnz qux quy quz ...
<sr> ... <pe> ...              # 已有 SketchReference axis
<sr> ... <pd> <axis> ...       # 新定义 axis，不记入 persistent bank
CRS 的 ResolvedGeometry 是 Recorder 构建 SelectionUse 的一种 source 语义，不是可引用的历史对象；不要将 probe 中根 selection ID 的重复直接解释成显式历史依赖。
5.3 Sketch Plane 与 Local CS
Dir6       ::= '<xp>' | '<xn>' | '<yp>' | '<yn>' | '<zp>' | '<zn>'
SketchCS   ::= Dir6 Q2[cs_origin] Q[rot] Q[scale]
Sketch     ::= '<ss>' PlaneChoice SketchCS Seq*(Profile) Seq*(SketchReference) '<es>'
Profile    ::= '<sp>' Seq+(Loop)
Loop       ::= '<sl>' Seq+(Curve2D)
Q2[cs_origin] 不是 Local Sketch 曲线的 [0,1] UV 点坐标。按照 Pointer-CAD v1 CoordinateSystem.to_vector/from_vector()，它是根据 Dir6 选定的两个全局坐标分量（固定在 [-1,1]）；第三个坐标由已选 Plane 方程解出。`Dir6` 同时确定法向符号和初始参考轴的选择；`Q[rot]` 为 [0,2π] 内的平面内旋转；`Q[scale]` 为 Local Sketch 尺度。PlaneChoice 中的基准平面与该 CS 共同确定 2D→3D 映射，不能重复使用 Scale。这一步必须直接参考 Pointer-CAD v1 的 cadmodel/coordinatesys.py，不能把两项 CS origin 当成平面局部 UV 偏移自行发明另一套参数化。

具体映射（Plane 原点 o0、单位法向 n，`Dir6` 选定两项世界坐标值 (a,b)）：
o = solve_missing_world_axis_coordinate(plane=(o0,n), dir6, a, b)
(U0,V0) = deterministic_plane_basis(plane=(o0,n), dir6, o)
Uθ = cosθ*U0 + sinθ*V0
Vθ = -sinθ*U0 + cosθ*V0
P_global(u,v) = o + scale*(u*Uθ + v*Vθ)
solve_missing_world_axis_coordinate 采用 Pointer-CAD v1 的 dominant-normal-axis 方案；如果选中的世界轴与 Plane normal 垂直而不能求解，Parser 判非法。相同实现在 Encoder/Decoder 两侧使用，不允许从 GT 补位。

Profile 必须在本 Sketch 上下文内定义；Loop 第一个为 outer loop，后续为 inner/hole，保持 CRS 的 canonical 顺序。若 Loop 的顺序会改变模型语义，Encoder 应用已有的规范顺序；不设计任意排列增强或循环移位训练机制。

不得添加 Pointer-CAD 旧的 point, <pe>/<pd> snapping choice。此处 <pd> 只能属于前面的 PlaneChoice/AxisChoice/EntityChoice。
5.4 曲线：Profile 2D 和 SketchReference 3D
Curve2D ::= '<ln>' Q2[uv]                               ; shared-endpoint loop line, current start only
          | '<arc>' Q2[uv] Q[sweep] ('<cw>' | '<ccw>')  ; start + sweep angle + winding
          | '<cir>' Q2[uv] Q[len]                    ; center + radius; standalone closed loop
          | '<ell>' Q2[uv] Q2[dir] Q[len] Q[len]     ; center, planar major-axis hint, major/minor radius
          | '<ear>' Q2[uv] Q2[dir] Q[len] Q[len] Q[sweep] Q[sweep] ; elliptic arc params
          | Nurbs2D
          | '<pl>' Seq+(Q2[uv])                     ; explicit polyline points
Nurbs2D ::= '<nu>' Q[degree] Seq+(Q2[uv]) '<kn>' Seq+(Q[knot]) Weights
Nurbs3D ::= '<nu>' Q[degree] Seq+(Q3[pos]) '<kn>' Seq+(Q[knot]) Weights
Weights ::= '<uw>' | '<w>' Seq+(Q[weight])
<ln> 和普通 <arc> 使用 Pointer-CAD 风格“当前曲线起点、下一曲线起点隐式为终点；最后一段回到第一段起点”，因此无需为相邻直线重复预测终点。Circle 作为独立闭合 Loop 的单一元素。Ellipse/EllipticalArc/NURBS 保留数学所需参数；若混合环在量化后端点不能一致且没有确定性合法恢复方式，过滤整条 Record，不通过 Snap Pointer 修复。椭圆弧第二个 sweep 类槽实际上分别代表起始参数角与有向跨度，Encoder/Decoder 以固定字段顺序解释；如源角度不在范围内则过滤。
Curve3D ::= '<ln>' Q3[pos] Q3[pos]                         ; Line3D endpoints
          | '<arc>' Q3[pos] Q3[pos] Q3[pos]               ; start/mid/end; derive Arc3D params
          | '<cir>' Q3[pos] Q3[dir] Q[len]               ; center/normal/radius
          | '<ell>' Q3[pos] Q3[dir] Q3[dir] Q[len] Q[len]
          | '<ear>' Q3[pos] Q3[dir] Q3[dir] Q[len] Q[len] Q[sweep] Q[sweep]
          | Nurbs3D
          | '<pl>' Seq+(Q3[pos])
Curve3D 只用于 SketchReference 的直接几何定义及确有此语法的输入；已有 EDGE/PATH 则优先用 P(K)，不再预测其完整几何。`<nu>` 的 2D/3D 控制点维度由所处 production 唯一决定，无 <2d>/<3d> token。三点 Arc 如共线、Circle normal=0 等直接报 unsupported/invalid。对于来源 CRS 的更冗余几何字段，Parser 从上述最小参数确定性补出（center、radius、reference vectors 等），不得访问未来 GT。
5.5 NURBS 的精确定义与边界
- degree ∈ {1,…,7}，单个 q token，非 uint。
- Pole 数量由 <nu> Q[degree] ... <end> 计算，最少 degree+1。NURBS2D 为 Q2 点列、NURBS3D 为 Q3 点列。
- <kn> 后是完整展开的非递减 Knot Values；重复值就是 multiplicity；首尾 Knot 仿射归一化到 [0,1]。`n_knots = n_poles + degree + 1` 适用于采用完整展开的标准非周期 B-spline production，源 CRS 的 Knot 表示先经确定性展开转换。若源数据与执行器的表示约定不一致且无法简单处理，过滤 record，不增加 gap/count codec。
- <uw> 对应所有权重为 1；`<w>` 后每个 Pole 对应一个归一化正权重 weight_i/max(weight)，数量由 Pole 数确定但仍用 <end> 终止。
- 本版不直接生成 periodic 曲线；不支持的周期记录 whole-record 过滤。已有 Periodic B-Rep EDGE 仍可用 Pointer 选择。
- 不做 knot/weight correction learning；量化导致不合法即过滤。
5.6 SketchReference 声明
SketchReference ::= '<ref>' RefGeometry Seq+(Role) [ProjectionData]
RefGeometry     ::= DirectPoint | Curve3D | DirectPlane
Role            ::= '<con>' | '<fi>' | '<proj>'
ProjectionData  ::= P(PROJECT_SOURCE) Q3[dir]  ; required iff Role list contains '<proj>'
SketchReference 的实体 reference_id 由 Recorder 在 Sketch commit 时分配；不在 Token 流出现。`<proj>` 来源严格对应 CRS 的 source, direction, mode，首版只支持 mode == 'projected'（不预测开放文本）；其他任意字符串 mode 视为 unsupported variant。`Role` 可以多选，但固定顺序、无重复；一个记录的 SketchReference 生效后才可被后续 Action Pointer 选择。CRS 现有 role 集合为 {construction,projected,feature_input}，不要创造额外 role。
6. 完整 12-Operation Grammar（模型实际输出的唯一语法）
以下所有 Seq*/`Seq+` 都真实输出自己的 <end>；`P(K)` 都真实输出 <pe>，且调用相同 Pointer Head；`D(G)` 都输出 <pd> 再输出直接几何。每个操作以 <es> 终止。`[<raw>]` 表示非默认 cleanup（缺省 UnifySameDomain），不是额外 cleanup 字段标签。
6.0 共用子语法
Combine   ::= '<new>' | '<join>' Seq+(P(BODY))
                      | '<cut>'  Seq+(P(BODY))
                      | '<int>'  Seq+(P(BODY))
               ; <new> has no participant list; others require one or more
Cleanup   ::= ['<raw>']
Bool      ::= '<yes>' | '<no>'
Start     ::= '<base>'
            | '<offset>' Q[disp]
            | '<from>' EntityChoice ['<offset>' Q[disp]]
ExtentDir ::= '<pos>' | '<neg>' | '<both>'
ExtrudeSide ::= '<dist>' Q[len] ['<tap>' Q[taper]] ['<pos>'|'<neg>']
              | '<thru>' ExtentDir ['<tap>' Q[taper]]
              | '<to>' EntityChoice ['<ch>'] ['<offset>' Q[disp]]
RevolveSide ::= '<ang>' Q[angle]
              | '<to>' EntityChoice ['<ch>'] ['<offset>' Q[disp]]
<pos>/<neg> 的缺省根据该 extent side 的 CRS 语义确定（首侧默认正向，第二侧按明确的 side 标识恢复；不能只靠 source JSON 的未显示字段）。`<both>` 只对 ThroughAll 使用；`<sym>` 有自己的对称 extent 解释。`Start` 默认 ProfilePlane，但仍使用显式 <base> 避免分支歧义。`<ch>` 表示 is_chained=true（缺省 false），`<offset>` 表示非零 offset（缺省精确零），`<tap>` 表示非零 taper（缺省精确零）。这些默认值是固定语法契约。

Combine 把操作语义与 participant bodies 绑定。除 <new> 外的 participant 列表不得为空；所有 Body 的合法性由执行器检查。即使真实数据中存在重复 Body ID，也不得通过隐式去重修复，按其源操作语义判非法或过滤。
6.1 Sketch
Sketch ::= '<ss>' PlaneChoice SketchCS Seq*(Profile) Seq*(SketchReference) '<es>'
- 当前 <ss> 是独立 Action，不再强制与 Extrude 成对合成一个 Step。
- 两段列表顺序：先 Profiles，再 References；两段均以自己的 <end> 终止。
- Loop 第一个外环、其余内环；参考已有 CRS Clockwise/Counterclockwise 语义计算轮廓方向或使用 Curve2D 的 <cw>/<ccw>，不为同一方向重复输出两个标签。
- 执行后新增 Profile/SketchReference 到后续 action 的 bank；当前 action 内不可 Pointer 选择尚未提交的 Profile。
- 没有 point snap：无顶点/边吸附查询、没有每个 CurvePoint 末尾的 <pe>/<pd>。
6.2 Extrude
Extrude ::= '<se>' Seq+(P(PROFILE)) Combine Start ExtrudeExtents ['<tw>' Q[angle]] Cleanup '<es>'
ExtrudeExtents ::= '<one>' ExtrudeSide
                 | '<two>' ExtrudeSide ExtrudeSide
                 | '<sym>' '<dist>' Q[len] ['<tap>' Q[taper]]
CRS fields：`profiles, operation, participant_bodies, start_extent, extent_type, extent_one, extent_two?, twist_angle?, cleanup`。`<sym>` 对应 Symmetric 的总距离；此情况下无方向字段且不允许 ToEntity/ThroughAll。`<tw>` 仅在 <one><dist>、零 taper 下支持；否则过滤。`ProfilePlaneStartDefinition` ↔ <base>，Offset/FromEntity 分别为独立开始分支。通过 <to> 保留 ToEntity 的 selection、is_chained、offset；若该 CRS variant 执行器实际不支持，过滤整个 Record。
6.3 Revolve
Revolve ::= '<sr>' Seq+(P(PROFILE)) AxisChoice Combine RevolveExtents Cleanup '<es>'
RevolveExtents ::= '<one>' RevolveSide
                 | '<two>' RevolveSide RevolveSide
                 | '<sym>' '<ang>' Q[angle]
AxisChoice：已有线性引用/EDGE 的 <pe>，直接线轴 <pd><axis> ...，或固定 WorldAxis。`AngleExtentDefinition` 与 ToEntity 由 <ang>/<to> 唯一识别。`<one><to>`/`<two><to>...` 映射 CRS 的 OneSide/TwoSidesToEntity variants；`<sym><ang>` 为一侧角度幅值（非负），CRS 总角度范围仍受 ≤2π 等约束。不要恢复 ANGLE_TURNS/UINT。凡是不能按当前运行时准确执行的直接拒绝 unsupported。
6.4 Sweep
Sweep ::= '<sw>' Seq+(P(PROFILE)) Seq+(PathSegment)
          ('<perp>' | '<para>')
          ('<right>' | '<round>' | '<trf>')
          Combine Cleanup '<es>'
PathSegment ::= P(PATH) ['<rev>']
PathSegment 顺序对应 path[]，`<rev>` 对应 is_opposed_to_entity=true，缺省 false。`PATH` bank 联合可用 EDGE 和之前声明的 SketchReference Curves，内部身份决定 CRS source。`<perp>/<para>` 对应非 Frenet / Frenet；Transition 三值对应 right/round/transformed。仅允许 CRS 已支持 Line/Arc/Circle/Ellipse/NurbsCurve 路径；直接新生成 Curve 作为 Path 而未声明为 SketchReference 的罕见情况 v1 过滤，不引入新的 Grammar 逃逸分支。
6.5 Loft
Loft ::= '<slo>' Seq+(P(PROFILE)) ('<smooth>' | '<ruled>') Combine Cleanup '<es>'
Sections 的 Pointer 顺序有意义；至少两个，来自不同已提交 Sketch，Section 不能含内环（依据 CRS 当前 validator）。尽管语法的 Seq+ 本身允许一个，Parser 执行语义检查会拒绝少于两个 Section。Interpolation 标签是离散枚举，不是数值。
6.6 Mirror
Mirror ::= '<sm>' Seq+(P(BODY)) PlaneChoice Bool '<es>'
Bool 对应 is_combine。`PlaneChoice` 最终确定一个 oriented frame3d 交给 CRS mirror_plane；Pointer source 若选已存在 planar FACE，则由其已提交几何确定 Plane frame。不得预测输出 Body 数量或 predecessor；Executor 根据 is_combine 和输入计算。
6.7 Shell
Shell ::= '<sh>' Seq*(P(BODY)) Seq*(P(FACE)) Q[len] Q[len]
          ('<sharp>' | '<rounded>') '<es>'
两个非负长度的固定顺序是 inside_thickness, outside_thickness。CRS 限制：不能同时为零或同时 >0；Face-based Shell 需要同一个 owner 的 PlaneSurface 面；整体抽壳与选面抽壳不能混用；无面向用户的新 tangent-chain 标签，`is_tangent_chain` 恒 false。不要用自动 FACE-owner mask 提前替模型纠正选择。
6.8 Fillet
Fillet ::= '<sf>' Q[len] Seq+(P(EDGE)) '<es>'
Radius >0；目标 EDGE 对应 input_entities.edges。`edge_propagation` 恒 TangentChain，不预测；所有 EDGE 必须属于同一 BODY 版本且 seed 唯一，不要用 no-repeat mask 强制唯一，模型若重复由执行器自然失败。
6.9 Chamfer
Chamfer ::= '<sc>' '<eq>' Q[len] Seq+(P(EDGE)) '<es>'
          | '<sc>' '<td>' Q[len] Q[len] Seq+(EdgeSidePair) '<es>'
EdgeSidePair ::= P(EDGE) P(FACE)
<eq> 一条 distance；`<td>` 两条 distance 对应 distance_one, distance_two。后续 EDGE/FACE 有序成对，FACE 指定距离一测量侧。Parser 按两两交替绑定，不依赖 sidecar 中隐藏的 subposition。不做 EDGE→incident FACE mask；允许学习时犯错，Executor 验证 B-Rep owner/incidence。`TangentChain` 固定、不预测。
6.10 Boolean
Boolean ::= '<sb>' ('<join>' | '<cut>' | '<int>')
            Seq+(P(BODY)) Seq*(P(BODY))
            ['<tol>' Q[len]] ['<glue>'] Cleanup '<es>'
两个列表依次为 target_bodies 和 tool_bodies，各自独立 <end>；Cut/Intersect 要求至少一个 Tool。`<tol>` 是显式可选容差；`<glue>` 只表示 Union 设为 true，缺省 false，Cut/Intersect 不允许。`keep_tools=false` 固定由 Decoder 填入，不预测。
6.11 Transform
Transform ::= '<st>' Seq+(P(BODY)) TransformSpec '<es>'
TransformSpec ::= '<move>' Q3[disp]
                | '<rot>' AxisChoice Q[angle]
<move> 的三分量顺序是 XYZ；零平移在源数据有意义时可以是一条 Action。旋转轴可用已有 AXIS Pointer，也可 <pd><axis> 直接生成（或 WorldAxis），内部转换成 CRS 的 Line3D(start,end)；`Q[angle]` 为有向角。输入 Body 与输出 Body 一一对应，输出元数据由 Recorder 生成。
6.12 Split
Split ::= '<spl>' P(BODY) PlaneChoice ('<top>'|'<bottom>'|'<all>') '<es>'
<top> 仅 keep_top；`<bottom>` 仅 keep_bottom；`<all>` 两侧都保留，不可二者都 false。`split_plane` 由 PlaneChoice 构造 Plane3D（Pointer 选中面/基准面时也由几何构造）；本 release 只支持 CRS 的单 Body Plane Split。
6.13 Model-level terminal（不是第 13 种 CAD Operation）
Program ::= Action* Terminal
Terminal ::= '<res>' Seq+(P(RESULT_BODY)) '<em>'
<res> 只能在所有 Action 提交成功后的最终 state 生成；至少选一条历史 BODY。没有 <res> 之前的中间 Action 不得引用将来产生的结果 Body。Recorder 用最终选择构建 CRS 的 result_bodies，不默认全部 Active Bodies，不预测 body_000xxx、checkpoint BBox、DAG predecessor 等内部元数据。重复 Body selection 不加 mask，但解析为非法 terminal。
7. 具体序列例子：编码、Pointer Bind、反馈、执行
下面的 q(...) 仅为可读示例占位，不是额外 Token；在训练数据中每个 q 都替换为整数 bin ID。
7.1 空状态 Sketch → Extrude → Fillet → Result
# At state S0: three datum candidates are available.
<ss> <pe>[datum:XY] <zp> q(cs_origin_a) q(cs_origin_b) q(rot) q(scale)
  <sp> <sl> <cir> q(cx) q(cy) q(radius) <end> <end>
  <end>     # end Profile list
  <end>     # end SketchReference list
<es>

# S1 has Profile P1, produced by the committed Sketch action.
<se> <pe>[PROFILE:P1] <end> <new> <base> <one> <dist> q(height) <es>

# S2 has Body B1, its B-Rep EDGE/FACE bank.
<sf> q(fillet_radius) <pe>[EDGE:E3] <end> <es>

# S3 has Body B2 (and old history B1).
<res> <pe>[BODY:B2] <end> <em>
注：`[datum:XY]` 这类方括号内标注是记录在 pointer binding sidecar 的候选身份，不是模型词表内容。`<pe>` 后使用选中真实候选 embedding 投影到 Qwen 维度，下一 token 才从对应条件状态继续生成；模型不会看到 datum:XY 文本。
7.2 两种 Sketch Plane 分支
# 复用现有面
<ss> <pe>[FACE:F7] ...

# 不使用 Pointer，直接定义一个 Plane：这是 `<pd>` 的合法用途
<ss> <pd> <plane> q(ox) q(oy) q(oz) q(nx) q(ny) q(nz) q(ux) q(uy) q(uz) ...

# 普通 2D 点，没有吸附选择，绝不输出 `<pe>`/`<pd>`
<ln> q(u0) q(v0)
<arc> q(u1) q(v1) q(angle) <cw>
7.3 TwoDistances Chamfer（Pointer 类型由位置推断）
<sc> <td> q(distance_one) q(distance_two)
   <pe>[EDGE:E5] <pe>[FACE:F2]
   <pe>[EDGE:E9] <pe>[FACE:F6]
<end> <es>
这里 4 个 <pe> 共用相同 Pointer Head；每个事件的 slot 由 Grammar parser 的状态（EDGE、FACE、EDGE、FACE）决定。无需 4 个种类不同的 <pe>，也不允许 GT supervision sidecar 才能解释第几个是 FACE。
7.4 NURBS
<nu> q(degree=3) q(u0) q(v0) ... q(un) q(vn) <end>
<kn> q(0) q(0) q(0) q(0) q(.5) q(1) q(1) q(1) q(1) <end>
<uw>
若 knots 经量化后不满足既定 NURBS representation/执行合法性，原 Record 过滤而不是重写 Knot codec。
8. Encoder、Model、Decoder 与 Action IR 的精确接口
8.1 训练编码器（CRS → Supervision）
对于每个 Record 和第 t 个 Action：
1. 从 已认证原始 CRS 读取按 sequence[index] 排列的动作；计算/读取该 Record 的统一 Global Normalize 与各 Sketch Local Normalize 参数。
2. 从 已经成功执行的前缀 S_t 构造 Native / 已提交 BODY、FACE、EDGE、PROFILE、SKETCH_REFERENCE bank；必要时复用已认证历史 Native，通过同一仿射变换转换特征。
3. 按 §6 唯一 production 写入 Token IDs。每个数值使用当前 Grammar Slot 指定的 Q[slot]、每个明确引用使用 <pe>。
4. 把 GT 引用绑定到当前候选的 CandidateKey（用于训练侧索引），同时记录预测 position、Grammar Slot 和 CandidateBank 可重构索引。对于 <pd>，不产生 pointer target。
5. 将 <es> 后的新状态提交；继续下一个 Action。最后根据 CRS result_bodies 生成独立 terminal <res> ... <em> 和 Body Pointer bindings。
6. 不写入旧版 Numeric r2 / token_v1 的兼容 Value IDs，直接生产新 schema supervision。
新训练例子的逻辑信息：
{
  "record_key": "...",
  "action_index": 12,
  "format": "pcad-extended-v1",
  "value_ids": [12, 405, 1028],
  "pointer_targets": [
    {"position": 17, "slot": "CHAMFER.EDGE", "target_candidate_key": "..."},
    {"position": 18, "slot": "CHAMFER.FACE", "target_candidate_key": "..."}
  ],
  "prefix_native_locator": "..."
}
上例仅表达逻辑字段，不规定具体 JSON 路径或 index 值。 不得把编译阶段的 slot 用作推理时可见的 GT 提示；推理 Parser 必须独立从 Token 序列恢复 Slot。`target_candidate_key` 不是模型输出字符串。
8.2 Candidate Encoding（128D）
类型	输入	Encode	Output
FACE	32×32 UV sampled XYZ/normal/curvature/validity + adjacency	2D CNN + Face-Adacency GNN	128D
EDGE	32 point samples of XYZ/tangent/derivative + topo context	1D CNN + GNN or existing edge-context module	128D
BODY	所属 FACE 的完整 GNN embedding	Mean/Max readout + small projection	128D
PROFILE	已提交 Sketch 的 Curve samples、Loop 集合及 outer/inner 标记、Frame	shared Curve CNN + minimal Loop/Profile aggregation	128D
SKETCH_REFERENCE	Curve → Curve CNN；Point/Axis/Plane → small param MLP	typed projector + existing Sketch role when necessary	128D


删除旧版 BODY 前 64 维硬截断、SketchReference 数值列表前 64 项截断；不要引入独立大型 Geometry Transformer 或任意复杂多级 GRU。若已有 UV-Net/GNN 函数可直接复用应复用。对共享候选空间必要的几何类型信号可以在候选投影中编码，不增加新的 model output labels。
8.3 Pointer Head + Teacher-forced feedback
令 h_t 为 Qwen hidden，`q_t = W_p(h_t)∈R^128`。由当前 Parser slot K 计算 C_K(S_t)={c_i}，计算 cosine similarity（按当前训练实现可有 τ）。
- Categorical：`<pe>` 仍是 Value/Label Head 预测的一枚 Grammar label。
- Selection：该位置额外计算一个 Pointer selection loss；单个 GT candidate 可用 CE，多个同义合法 positive 可沿用原 Pointer-CAD 的集合式目标。不要为此增加新的监督 Head。
- Feedback：下一个 token 输入为 Embed(<pe>) + W_feedback(c_selected)（允许复用现有已验证的等价具体实现）。不是 W_feedback(q_t)。
- <pd>：只有普通 categorical embedding/CE；不运行 Pointer Head、不附加 Candidate embedding。
- Teacher forcing：按照 GT CandidateKey 选择已经存在于 GT 前缀 的实体。
- Free rollout：根据模型实际的 Pointer score 选中实体，并反馈这一实体；下一个 Action 的 state 从本次真实执行结果生成，不使用 GT future state。
- 不使用 no-repeat、EDGE–FACE incidence mask、自动换一个合法候选。类型槽约束不等于 GT 合法性掩码。
8.4 预测 Decoder（Action-level）
input: current committed state S_t, image/context, generated Label/Value/Pointer events
  ↓
parse exactly one operation from its opening label through `<es>`
  ↓
decode each Q using known slot range; bind each `<pe>` via actual C_K(S_t)
  ↓
construct typed Action IR matching CRS v0.7 runtime fields/defaults
  ↓
semantic validation & execution (CAD kernel)
  ↓
if success: commit new Body/Sketch/Profile/Reference + geometry; rebuild state
if failure: report failure; no hidden GT fix or automatic alternative geometry
  ↓
repeat or parse terminal `<res>` ... `<em>` at final state
Source handling: 指针绑定后得到候选的真实 source/owner，Recorder 建立正确的 SelectionUse。`<pd><plane>` 在该 Action 产生 source=ResolvedGeometry 的直接值，不注册进持久 RG bank；相同几何的根级 selection interning 由 CRS recorder 自行做。`<pe>` 选 SketchReference 则必须保留 source=SketchReference 与真实 reference_id。 BODY 和 PROFILE 直接绑定对应历史实体 ID，不预测 ID 字符串。

Strict inferability: Parser 不能依赖训练 JSON 的 pointer_targets.slot、未生成的 value fields、未来 B-Rep 或 GT response；模型可见的 token+实际 pointer selections+已提交 state 必须足够构造 Action IR。若一个操作 production 无法独立解析，优先修复本文对应 production 的语法歧义，不得偷用 sidecar。
8.5 Finalization
完成所有实际 Action 后 Terminal 使用已提交历史 BODY bank。Encoder 把原 CRS result_bodies 中每个引用转为一枚 <pe> 绑定；Recorder 根据预测结果填充新 CRS result_bodies，无需预测 Body DAG / result names。终止时不再输出 <es>；最终只能是 <res> ... <end> <em>。
9. Mixed500K 与 ACP/AOSS 生产契约
9.1 不改变的源
- CRS v0.7-certified 源 Record、原始 Image assets、原始 PointCloud、旧版 Native/候选索引均作为只读参考。
- 另一位博士的 CCI 正在使用 500K 做 Image+PointCloud→CQ 训练；不得 SSH/同步/触碰 /mnt/afs/260010167/ 相关数据、日志、运行目录与 checkpoint。
- AOSS 上有独立的全来源 PointCloud 再生产；不得抢占、修改或使本任务依赖其完成。
- 旧 r3/r4 训练数据及 checkpoint 不做兼容迁移；也不能删除正在被其他任务使用的旧资产。
9.2 新 derived 产物
建议的独立路径（创建前检查具体权限与磁盘，不覆盖已存在目标）：
/mnt/afs/L202500475/Pointer-CAD-pcad-extended-v1/              # new code worktree
/mnt/afs/L202500475/derived/pcad-extended-v1/shards/          # independent ACP shard outputs
/mnt/afs/L202500475/derived/pcad-extended-v1/final/           # index merge
/mnt/aoss/cad-mllm-stageone/derived/pcad-extended-v1/         # published assets
新 Native / Supervision 约定：
- 整个 CAD Record 只有一个 global canonical transform；Sketch 独立 local parameter normalization，但提交的 OCC/B-Rep states 与 Native 统一在 global frame。
- 保留 Record/Action identities、operation order、split membership、已认证 source geometry 的 owner 关系和可恢复的 CandidateKeys；不能直接重用旧 token positions / value_ids / pointer spans，因为新语法长度已经改变。
- 对旧 Native 可由相同 global 平移和均匀缩放得到的字段，直接转换并复用，不必须再次 OCC sampling；必要重新采样的字段才调用现有采样器。
- XYZ：`p' = s*(p-c)`；单位 normal/tangent 方向不变（需归一化）；一阶位置导数随 s 缩放；曲率需按量纲缩放（Gaussian curvature 通常除以 s²）；不能将曲率与法向按 XYZ 坐标规则直接相乘。
- 需从新 Grammar/新 Normalized State 重新建立 value_ids、typed pointer bindings、position metadata、最终 Body terminal bindings 和所有新的 candidate feature tensor locators。
- 单个 Record 不满足 numeric range、NURBS、直接几何或 operation support 时，whole-record filter；不跳过中间 Action、不直接替换 GT 未来状态。
初始输入数（过滤前）：
Split	Records	Actions
Train	41,285	500,018
Val	768	13,811
Test	1,536	27,050
Total	43,589	540,879


这些数字是原始目标，不是必须通过的 hard gate。报告新数据保留率与各 Operation/source 的过滤数即可；不为凑足 500K actions 引入新 codec，也不跨 Split 挪数据。
9.3 最短执行路径
1. 在用户本地 CCI 新建单一干净开发 worktree。只读复用旧 token_v1、Native reader、CandidateBank、UV-Net、GNN 和 executor 的可用部分；不复写旧生产数据。
2. 按本文直接实现 Label/Value Encoder、Pointer Slot builder、Action-level Decoder 和新 1024 bin tables。若运行时字段无法精确表示，清晰记录 unsupported variant，不临时加入其它 Grammar token。
3. 做 bounded real-record smoke，覆盖 12 个 Operation family（可用现有测试/样本；不足时记录缺口），验证 forward encode、decode、Pointer bind、执行及新 Native 坐标一致；随后做少量真实 Qwen forward/backward。
4. 生产 Script 按完整 Record 分 chunk，使用现有 action-count indexes 配平（无需再次全量解析原 CRS）。ACP 每 job 配置 64 CPU，独立读源、独立写输出；由用户手动启动，Codex 只准备 scripts/manifests/launch commands。
5. 对已完成 shards 合并新索引，发布新 AOSS derived 路径；不重新做 upstream CQ→CRS、不做全量额外 OCC replay、文件 hash 或复杂版本回滚。
6. 并行地可在本地 CCI 单 H100 用小量新语法/Native 记录验证 micro-overfit；不等待 500K 全部完成。远程博士训练不可干扰。
9.4 最小必要验证（不要求大量重复扫描）
- 所有真实输出 Grammar labels 在本文件词表中定义；`<pd>` 只用于直接 ReferenceChoice；无 Sketch snap、UINT、predictive delta。
- 12 operations 的 representative examples 能 encode -> parse/bind -> execute，用记录级几何/合法性 smoke 而非全量复杂几何验证。
- 具有两个以上 Pointer 的例子（Chamfer EDGE/FACE、Boolean target/tools、Sweep PATH、terminal BODY）能由 visible grammar 唯一确定 Slot 和列表边界。
- 对少量代表样本的 Normalized Native/Vector/frame 一致性做检查；局部 Sketch frame 与全局 B-Rep 一致。
- 生产时只做必要的每 Record parse/encode 结果判定和简单计数统计；不二次 full-source validation。
10. Codex 交付清单与拒绝条件
Deliver now:
1. docs/pcad_extended_v1/REPRESENTATION_SPEC.md — 将本文件原样作为设计约束加入仓库，不要静默改写其模型语义。
2. 可执行 grammar_registry / 1024 quantizer / CRS action encoder / token+pointer decoder。
3. 单一 Label/Value head 和 Pointer head 的功能接通（含正确 selected candidate feedback）。
4. FACE/EDGE/BODY/PROFILE/SKETCH_REFERENCE candidate feature & registry，无 RG bank。
5. 12 操作 bounded 示例 + decode/execute 结果（对于实际 unsupported variants 列出明确原因）。
6. 本地新 Native + Supervision small pilot + 64CPU ACP shard launch scripts / commands。
7. 数据发布的必要路径、终止 terminal 示例、已有源和新产物的映射说明、一个简短状态报告。
Forbidden without user approval:
- 修改模型架构 / 增加第 3 个 head，增加 GT future geometry，加入端点吸附，恢复 edge-face/no-repeat masks，创建 ResolvedGeometryBank。
- 引入旧 r3/r4 / Numeric r2 兼容层、UINT、复杂精度修复、通用 Surface/NURBS escape decoder。
- 擅自修改本文 Grammar/quantization ranges 或自动扩大 unsupported variants 的生产支持范围。
- 擅自启动/重启 ACP、博士 CCI 的训练、AOSS 点云任务或远程 4GPU DDP。
- 在未说明的情况下静默丢弃整个 Operation family、冒充所有变体均已支持、把 token reconstruction 当成推理能力。
Real blocking issue policy: 若遇到源 CRS 明确的语义与本文固定 production 相冲突，优先复用已实现 CRS/runtime 的确定性规则；若不可能无损表示，则标识精确的变体/字段并过滤 Record。不要凭空创建新的 Grammar/Codec；只有阻断代表性操作 family 时才向用户报告必要设计问题。
11. 来源与决策记录
1. User-provided crs-v0.7-json-definitions.md：12 类 Operation 及 runtime semantics、GeometryValue、SketchReference/ResolvedGeometry source、Body DAG/result bodies。
2. Qi et al., Pointer-CAD: Unifying B-Rep and Command Sequences via Pointer-based Edges & Faces Selection (2026)：Label/Value + Pointer 双头、Face/Edge sampled geometry + GNN、incremental execution、Pointer-CAD grammar/Sketch normalization 思路。我们显式取消该论文 Sketch snapping，并增加 <pd> 作为 no-pointer branch marker。
3. User-provided unified-token-vocabulary-final-20261104.tar.gz：已有工作可复用的 UV-Net/GNN、Pointer feedback、Native & Mixed500K supervision plumbing；不将其旧 Token Grammar 当成新设计。
4. User-provided ResolvedGeometry Reuse Probe：有重复的直接 Plane 值，但不证明显式历史引用；团队最终选择不建立 persistent RG Bank。
5. 设计取舍：优先简洁、最短可训练、按现有 validated records 重用 pipeline、最小必要验证、禁止过度工程化。

12. 用户后续修订：第二头等长占位（2026-11-05）
用户要求“为了等长加一个占位符，比如 <na>”。本节覆盖此前仅稀疏保存 Pointer events 的存储接口，以上原始规格正文保持原文。
- 每个 Action/Terminal 新增 pointer_values，与 value_ids 严格等长。
- 第一头位置为 <pe> 时，对应 pointer_values 保存实际 CandidateKey；其他所有位置（包括 <pd>、数值和结束标签）填字符串 <na>。
- <na> 只属于第二头的对齐表示，不加入第一头 Label/Value vocabulary，不增加候选类别、预测头、loss 或可训练 embedding。
- 训练忽略 <na> 位置的 Pointer loss 和反馈；自由生成在非 <pe> 位置确定性填写 <na>。只有 <pe> 调用 Pointer Head。
- pointer_targets 保留为稀疏诊断/索引元数据；模型训练直接读取 pointer_values，语法槽仍由可见 token 独立推导。
- Decoder 可用 pointer_selections(value_ids, pointer_values) 得到实际选择。长度不等、<pe> 对应 <na> 或非 <pe> 对应候选均为非法。
例如：第一头 [<res>, <pe>, <end>, <em>]；第二头 [<na>, CandidateKey(BODY), <na>, <na>]。
