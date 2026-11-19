"""Build the compact handoff from persisted evidence, without running experiments."""

import json, os, subprocess, datetime
from pathlib import Path

R = Path("/mnt/afs/L202500475/experiment/sketch-v22-pointer-topology-repair-20261103")
A = Path(
    "/mnt/aoss/cad-mllm-stageone/handoffs/sketch-v22-pointer-topology-repair-20261103"
)
W = Path(__file__).resolve().parents[1]
env = dict(os.environ, GIT_CONFIG_GLOBAL=str(R / "gitconfig"))
commit = subprocess.check_output(
    ["git", "rev-parse", "HEAD"], cwd=W, env=env, text=True
).strip()
logs = subprocess.check_output(
    ["git", "log", "--format=%H %s", "96c14283294e76f55dbcf8ee4abe8ed0fd94b0d8..HEAD"],
    cwd=W,
    env=env,
    text=True,
)
(R / "commits.txt").write_text("BASE 96c14283294e76f55dbcf8ee4abe8ed0fd94b0d8\n" + logs)
cp = R / "experiment/joint-04/step60.pt"
n = json.load(open(R / "metrics/numeric-summary.json"))
pairs = json.load(open(R / "metrics/paired-summary.json"))["60"]
d = json.load(open(R / "metrics/data-status.json"))
step = json.load(open(R / "metrics/predicted-numeric-STEP-readback60.json"))
report = f"""# Sketch v2.2 / Pointer topology — Final report

**NO-GO for Mixed500K-v3 L4/L5 production.** 表示与已知拓扑合同已修复并在真实数据上通过局部检查；联合训练和 checkpoint 已完成，但数值学习退化、Count/终止失败、loose EDGE 的未知邻接仍阻止正式生产。

本轮没有启动500K监督转换/训练，没有改split、CRS、Native、CandidateBank，没有全量OCC Replay。未重跑历史P0/P1/P2训练。全部训练量为 **Numeric50 + Joint60 =110 optimizer updates**。Joint60是同一轨迹48+12；后12步由真实executor混body失败触发，恢复原model和optimizer。两个早期joint启动错误都在0 updates时退出，保留原日志。

## 1. Source and exact artifacts

- Final code: `{commit}`；branch `repair/sketch-v22-pointer-topology-20261103`。
- Worktree: `{W}`；baseline `96c14283294e76f55dbcf8ee4abe8ed0fd94b0d8`。Recovery及原validation分支未覆盖。
- AFS: `{R}`。
- AOSS: `{A}`。
- Package: `sketch-v22-pointer-topology-repair-20261103.tar.gz`；model/optimizer独立附件 `checkpoints/joint-step60.pt`。
- Joint checkpoint: `{cp}`；来自统一step0 `pre500k-a8843bcf99455af68fb9d8cb`。没有拼接Numeric50/P0/P1/P2权重。
- 原验证、原survey与cohort直接复用；历史P1用于只读full-bank诊断。

## 2. Sketch v2.2 field contract

| 字段 | 实际编码与解码 | 边界 |
|---|---|---|
| Initial Knot | target asinh(u0/10)，decode 10*sinh(z) | 保留原domain；不读取未来GT范围 |
| 后续Knot | 二类REPEAT/ADVANCE；REPEAT直接复用previous；ADVANCE=previous+10*softplus(z) | inverse-softplus target；精确相等才repeat；数值下溢/溢出/增量丢失显式失败 |
| Degree | 1–25离散头（OCC MaxDegree_s实查25） | 0被mask；不使用257整数类 |
| 整数/Count | 固定big-endian [hi,lo]，两个256类子头，0–65535 | 2051/2058精确codec测试；CP最低Degree+1；显式Knot Count |
| Positive length | radius/major/minor等真实字段：0.1*softplus(z) | Circle、world Arc、Ellipse及FilletRadius有明确parser角色；local Arc半径由几何推导并拒绝退化 |
| Weight | softplus(z)；数组长度由CP Count决定 | 真实调查没有非单位Weight，不作泛化断言 |
| 其他 | signed_length/angle/dimensionless/direction等原有语义保留 | 未将坐标、位移变为正值；nonnegative_length为registry类别，未无依据扩展字段 |

Count的两个子位置位于一个固定数值causal site，使用并列head；不增加Qwen文本位置。N1仍为每个物理数值一个feedback slot，添加语义role embedding；length feedback0.05m、signed length target0.1m。canonical121 grammar、Action offsets、Pointer use-sites、CandidateKey、source maps与v2.1保持一致。v2.1 legacy可独立使用，v2.2要求schema标记。具体字段表在`configs/v22-numeric-schema.json`。

Knot Count没有从CP+degree推导；periodicity字段原样保留。OCC调用路径在v2.2 worker内改为精确相等归并multiplicity，去掉原构造器1e-12近似合并。没有修改外部CAD源、原始数据或其他worktree。

**剩余表示边界：ChamferDistance仍沿用legacy signed length，本轮真实预测出现负值。它应在下一轮按CRS正距离语义同时修改训练target和decoder；不能仅对当前checkpoint推理值做clamp。ResultBodyOrdinal也使用uint16整数头，当前存在预测99的失败。**

## 3. GT / CPU / CAD checks

- 复用12 records（6 train/6 heldout），共78个NURBS对象；全部GT往返通过。
- 最大Knot误差1.7763568394002505e-15，重复结构、Degree、CP、Weight、periodicity一致；command/Action/Pointer/source maps逐项一致。
- 78/78原曲线与往返曲线通过OCC构造/isValid，最大长度差1.734723475976807e-18m。
- 此12-record cohort实际max CP178/Knot182。2051/2058是历史survey最大值及本轮整数codec测试覆盖，**不是本轮大Count学习成功证据**。历史620对象、Degree1–6、CP2051、Knot731.76367调查未重新扫描。
- 测试：legacy先前24项通过；结构/legacy组合31项通过；最后owner-scope增补后4项topology测试通过（计数有重叠，不相加宣称独立总数）。
- 真实periodic及非单位Weight：**UNVERIFIED**。纯codec保留字段的测试不等于真实CAD样本验证。
- 原始证据：`metrics/roundtrip.json`、`metrics/occ-roundtrip.json`、`experiments/structural-final-tests.log`、`experiments/topology-final-tests.log`。

## 4. Numeric50 GPU probe

统一step0；AdamW lr1e-4/weight_decay0.01；gradclip1；50实际updates；配置与每步loss/gradient在`experiments/numeric-01/`。Train6条NURBS action包含6曲线；heldout6条action包含72曲线，微平均受曲线分布影响。

| Heldout metric | 实测 |
|---|---:|
| Degree exact | 88.89%（64/72） |
| CP Count exact | 65.28%（47/72） |
| Knot Count exact | 12.50%（9/72） |
| signed-coordinate MAE | 0.03684208m（338 scalar sites） |
| Knot累计解码MAE | 7.04826981（430 knots） |
| 非递减序列 | 72/72 |
| 重复模式完全正确 | 0/72 |
| 全部repeat的退化序列 | 5/72 |

Knot累计指标使用GT-prefix hidden/logits、预测增量累计、固定GT count；**不是fully free-running**。训练集累计Knot MAE103.3676，说明大跨度累计错误仍严重。历史Coordinate MAE0.02812m，本轮没有达到“不退化”的目标。这个cohort所选actions没有Radius scalar，不能从它声明heldout Radius学习有效。独立真实ordinary Circle检查有正值输出；Joint60为1/1正值，但半径MAE0.45894m，几何保真度差。

各role loss/gradient详见`experiments/role-gradients50/results.json`与`role-gradients60/results.json`（0 updates诊断）。Numeric50的真实sample-09933/action12：加权shared-scalar梯度norm，coordinate26.03、initial Knot2.69、step Knot12.48。Joint60同一action分别810.62、53.68、50.66。当前不能把退化单独归咎于Knot；数值任务整体尺度/训练稳定性需要修复。

## 5. EDGE-FACE topology

复用sample-08257/a15、36382/a11、47597/a3、29468/a2，18 pairs；不重建Native/CandidateBank。

- CandidateKey建立EDGE→incident FACE集合；限定action/list/unit内的对应FACE。
- EDGE no-repeat保留；FACE跨不同EDGE合法复用保留。
- loose/unknown incidence采用same-owner FACE fallback；集合不能因无图邻接直接变空。该fallback不等于已证明incident。
- 实际executor发现同一seed list跨body失败，因此加入首个已选EDGE的owner约束；后续EDGE同owner。首选仍保留历史实体，未加入active-only筛选。此合同也按CRS用于普通Fillet/Chamfer EDGE list，Boolean等不受影响。
- known GT incident17/18，loose GT1/18；全部GT18/18 eligible。GNN row与CandidateKey对齐。
- Joint60：预测eligible18/18，known incident17/18，fallback1/18；exact pair8/18、EDGE8/18、FACE9/18；GT FACE reuse7、预测reuse7。
- **预测配对动作executor commit4/4**；其中3条受单action外部界限停止，并非完整程序结束。固定GT grammar/numeric/cardinality，只有Pointer为模型预测。
- Joint48初始结果commit2/4；两条混owner失败是repair的实际证据。60步结果同时包含12步继续学习和mask变化，不能归因为单一学习收益。
- 最终C多history失败中，2条EDGE属于loose fallback，另2条已知incidence均正确；executor拒绝未知拓扑pair。保留此反例，未扩大mask或伪造GT邻接。

证据：`experiments/paired-joint60/results.json`、`paired-executor60/results.json`、`metrics/failed-free-pair-native-audit.json`。GPU forward/backward成功不是泛化证据；GNN score/feedback真实参与，未声称已证实heldout收益。

## 6. 20,445-bank diagnosis

仅对历史P1（100旧updates）做一次成功full-bank诊断，0新增updates；一次先前forward后因Python registry访问错误退出，日志保留。没有新retrieval/reranker，没有top10截断。

- 20,445候选，280 GT；active840，historical19,605；GT全属于body_000098的840条EDGE。首个预测owner正确。
- 全bank GT rank：p25=138，median460.5，p75=817.25，p95=1626.45，max1969。
- 同owner描述性rank median295.5、max716：owner filtering不能解决排序问题。这不是新的owner-filter训练实验。
- 随机512候选最近邻cosine median0.9999147；GT同owner最近邻median0.9930245、跨owner0.9972214。
- Graph context同owner最近邻median0.9239830，表明graph有区分信息；局部去掉graph additive score会改变logit，max差中位0.9673。这不等于受控训练/feedback收益。
- 相邻query对共同负样本score相关median0.9999982；280个GT-prefix位置只产生10个不同argmax。固定query对unordered set未必错误，不能据此单独证明feedback为根因。
- 复用旧完整predicted-prefix：75/280 recall=26.7857%，exact set=false；GT-prefix argmax union仅8/280，具有大量重复。两种prefix统计定义不同。
- 最终合法prefix-owner mask保留原20445 row/indices：首选20445，第二slot839，最后561；280 GT全保留。未使用未来GT集合，未删除历史bank。

判断：A负样本干扰有证据；B表示相似有强证据；C query/state适应不足有现象但因果未证实；D owner身份可用但历史/几何相似未充分区分。优先在合法owner子集中检查排序/selection-state信号，**暂不开发全局retrieval层**。

证据：`experiments/large-bank-P1-02/diagnostic.json`、`full-bank-evidence.npz`（完整scores/embeddings）、`metrics/large-bank-supplement.json`、`historical-P1-large-prefix.json`、`large-owner-mask.json`。

## 7. One real joint trajectory

Qwen3.5-2B统一step0；同一AdamW训练所有参与模块；原基础模型冻结、LoRA更新。48步训练代码0d7c8aa7c5a1eab4022d2032fda7685b8a8deb52；12步resume代码be487e2fc466b6ae71c61c02d01ab3979d304a04。随后普通EDGE owner合法性修复用于最终推理/未来训练，未更改checkpoint权重，也没有超过60步。

实际60 updates：ordinary两action20、NURBS10、paired20、plain EDGE5、large bank5。11 physical records（train9 + heldout2）；12个训练schedule entries含ordinary重复。精确IDs见`cohort/joint-rows.json`。原stress67380已成为joint功能训练样本，joint结果不得当作heldout。

`metrics/joint-checkpoint-audit-60.json`验证连续1..60日志、单optimizer状态、372个LoRA张量及grammar、FRAME3/scalar、Degree、count_hi/lo、repeat/advance、role feedback、NumericEncoder、EDGE/FACE Pointer、GNN、Pointer feedback均更新。没有出现的record head不声称训练充分。checkpoint48未存RNG，resume重设seed20261103；60保存CPU/CUDA RNG。模型与optimizer完全承接，不保证中断前后bit-identical dropout序列。

Joint60 heldout仅2条action：Degree50%、CP Count0%、Knot Count50%；coordinate MAE0.467668m，Knot累计MAE605.868（10 knots）。这条轨迹验证了共用训练接口，**数值质量不合格，不能冻结为production模型**。

## 8. Joint generation / execution

全部使用同一轨迹的checkpoint；最终以Joint60为准。A脚本GT control在48阶段验证（无模型预测，接口相同）；最终B/C各5条。每条60s/192 atoms上限，外部停止不会记为模型termination。

| Record / action | A GT control commit | B 预测数值+GT其他结构 | C 完全自由新动作 |
|---|---:|---|---|
| cadevolve…4c56e440abf1498e6603f276，0起两步 | 2/2，STEP | 2/2，完整STEP | Sketch在192 atoms仍未结束 |
| sample-09963/a2 NURBS | 1/1 | CP Count改变，后续GT结构不兼容 | 模型选Chamfer；负距离，CAD失败 |
| sample-09933/a12 multi-history | 1/1 | CP Count改变，后续GT结构不兼容 | 模型选Chamfer；loose fallback非manifold |
| sample-29468/a2 paired | 1/1 | 负Chamfer距离，CAD失败 | 负Chamfer距离，CAD失败 |
| sample-23003/a3（实际Chamfer，旧job label为fillet） | 1/1，STEP | CAD失败，且root ordinal预测99 | 不停止选EDGE直到合法bank耗尽 |

B的完整STEP：`experiments/generation-joint60/ordinary-complete-program-B/generated.step`，实际读回isValid=true，1 solid，{step["bytes"]} bytes。全部数值来自Joint60，grammar/Pointer是GT control；这证明数值+接口能提交完整实体，但不证明保真度或完全自由生成。**C完整有效STEP=0/5**。最终C0个action commit；48阶段C曾提交1个Sketch后PROFILE选择不终止。

Large history104 actions：旧120s超时发生于0生成tokens/0新actions，源码state_from_prefix逐条execute_feature重放104步。复用Native快照完成GPU训练/诊断，未重复这个已知昂贵live初始化。完整large-bank C/STEP仍未验证。见`metrics/large-bank-history-init.json`。

## 9. Data / production / minimum remaining work

Data Session receipt仍为ready_for_review_not_published；实际计划AOSS `/mnt/aoss/mixed500k-v3`不存在，v2 complete.json存在。Train41,285/500,018 actions，Val768，Test1,536；167 delta shards/24.410GB保留，未代替Data Session发布。

**NO-GO**，理由不是某个Hit@1，而是Joint数值退化、Count/repeat语义学习失败、终止失败及未知拓扑fallback反例。可复用v2.2 codec/compiler、GT往返、known incidence mask、60-step联合model+optimizer；不重做历史训练。

最多优先以下3项：
1. 按真实失败补齐ChamferDistance正值target/decoder；检查joint各loss/gradient尺度并修复数值退化；保留uint16和有序Knot，先在同一小cohort复查Count/repeat及coordinates，不能以正值/有序代替准确性。
2. 在同一联合轨迹中做明确有界的完整两action学习/终止验证，使用predicted-state prefix；通过真正C的完整STEP后再讨论production。不要合并独立checkpoint。
3. 对loose EDGE仅做必要的executor局部邻接确认；保留那条真实合法GT fallback。Large bank沿合法prefix owner840子集诊断排序/状态信息，复用现有全scores，不新建完整检索系统。

后续若通过，仅重新编译必要L4/L5 supervision/positions/source maps/use-sites；原CRS/Native/CandidateBank/splits保持原资产。

## 10. Reproduction and persistence

所有训练stdout/stderr、configs、cohort、raw per-site metrics、generation traces、STEP、失败记录均在AFS。运行入口：`scripts/probe_v22_learning.py`、`validate_v22_pairs.py`、`generate_joint_v22.py`、`diagnose_large_bank_v22.py`。复现参数可从对应startup日志/config/actions及HANDOFF精确读取；不要默认重跑已完成实验。

项目安全saver在start/结构/topology/joint48/joint60/最终阶段运行，实际路径和errors见`session-saves/*/receipt.json`或对应save日志。最终snapshot独立打包，AOSS上传与实际读回receipt见DELIVERY.json。主包不含完整Qwen、数据集、Native packs或重复checkpoint；联合task/LoRA+optimizer checkpoint单独附件（基础Qwen路径在environment.json）。
"""
(R / "REPORT.md").write_text(report)
hand = f'''# Handoff — NO-GO, resume existing trajectory

Final code `{commit}` / branch `repair/sketch-v22-pointer-topology-20261103`.
Worktree `{W}`. Base96c1428, recovery branch preserved.

Read REPORT.md, CONFIG.md, metrics/numeric-summary.json, metrics/paired-summary.json, metrics/generation-summary.json. Do not repeat Numeric50/P0/P1/P2 or re-scan data.

Latest actual joint checkpoint `{cp}` (60 optimizer updates). Optimizer included; same trajectory48+12; step0 IDpre500k-a8843bcf99455af68fb9d8cb. Numeric50 is diagnostic only; never merge its weights. AOSS backup `{A}/checkpoints/joint-step60.pt` read back with torch.load and a real tensor read.

Exact recovery commands (read-only; does not restart training):
```bash
cd {W}
export GIT_CONFIG_GLOBAL={R}/gitconfig
git status --short
git log -4 --oneline
cat {R}/REPORT.md
bash scripts/run_unified.sh - <<'PYCODE'
import torch
p = "{cp}"
s = torch.load(p, map_location="cpu", mmap=True, weights_only=False)
assert s["global_step"] == 60 and s["trajectory"]["shared_optimizer"]
print(s["trajectory"])
print("optimizer parameter states", len(s["optimizer"]["state"]))
PYCODE
```

To restore a live model for a newly scoped follow-up, use existing `scripts.infer_pointer_v06.load_model(Path(checkpoint), torch.device('cuda:0'))`, then construct AdamW over requires_grad parameters in model order and `optimizer.load_state_dict(saved['optimizer'])`. Restore saved CPU/CUDA RNG if exact continuation is required. Current probe's60-step guard bounds this completed session; do not treat a fresh independent run as a continuation.

Implemented structural contracts: monotone repeat/delta Knot, uint16 fixed subheads, positive radius, versioned sidecars/source map preservation; EDGE-FACE incidence with loose same-owner fallback; prefix-owner scope for all Fillet/Chamfer seed lists. Final inference includes plain EDGE owner rule added after training based on executor evidence; no parameters changed by that rule.

Remaining minimal work is the3 items in REPORT section9. In particular ChamferDistance still signed and can go negative; joint numeric accuracy/termination is unacceptable; loose fallback can fail actual CAD. These are real blockers, not speculative requests to rebuild architecture. v3 not published; no permission to alter Data Session indexes/assets or launch production.

Latest validated control STEP: `experiments/generation-joint60/ordinary-complete-program-B/generated.step`,1 valid solid, predicted numeric with GT grammar/pointers. C0/5 full STEP. Paired predicted selections commit4/4, exact8/18. Keep these protocols separate.

Source training provenance: joint48 at0d7c8aa, resume12 atbe487e2. All required task/LoRA modules changed; audit in metrics/joint-checkpoint-audit-60.json. Independent old experiments and raw failures remain intact.
'''
(R / "HANDOFF.md").write_text(hand)
with (R / "PROGRESS.md").open("a") as f:
    f.write(
        f"\n- {datetime.datetime.now(datetime.timezone.utc).isoformat()}: final evidence assembled. Numeric50+Joint60 complete; paired60 commit4/4, exact8/18; B1/5 complete STEP, C0/5; large full-bank scores saved; v3 publication absent. NO-GO. Packaging/persistence next.\n"
    )
print(commit, "REPORT/HANDOFF written")
