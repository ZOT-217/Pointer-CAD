Codex Task — Implement PCAD Extended v1.1 in One Integrated Pass
FIRST READ: PCAD_Extended_V1_1_Final_Design_and_Execution_Spec.md in full. It is the authoritative design. The earlier v1 spec is only for unchanged CRS operation/runtime details. Do not follow conflicting old <pe>/<pd>, <ref>, <res>, CE-loss, or degree-bin clauses.
Objective
Implement the complete v1.1 representation and data-pipeline changes in one coordinated task, run a bounded real-data encode/decode/execute + Qwen forward/backward pilot, and prepare the full Mixed500K derived-data jobs. Target one working day. Do not split the work into seven approval phases or ask for confirmation after each subtask.
Locked design
- Qwen3.5-2B; one Label/Value head + one shared 128D Pointer head.
- Explicit typed Pointer tokens: <pedge>, <pface>, <pbody>, <pprof>, <pref>; one shared Pointer head dispatches by token type.
- Sketch persistent references are explicit <cref> independent vector sub-steps inside Sketch Action; they enter the Reference bank only after Sketch commit.
- Sketch Plane: <pface> to select an existing B-Rep Face, or <cplane> to construct a Plane/Frame directly. No <pplane>, <pdatum>, or separate Plane/CS pointer mechanism.
- Direct one-shot geometry uses <cplane> / <caxis>. Remove <pd> and generic <pe> completely.
- NA is sidecar-only alignment padding, never a model token or prediction target.
- No Sketch snapping.
- Numeric: shared 1024 bins; semantic slot names in metadata; no role tokens or extra heads.
- NURBS degree: <deg1> … <deg7>; poles/knots/weights remain direct sequences.
- Remove terminal <res> selection. Derive a pruned record view by backward dependency closure from CRS result_bodies; terminate the retained program with <em>.
- Pointer-CAD v1 sigmoid contrastive Pointer loss. Single GT pointer: singleton positive. Unordered multi-entity list: remaining GT targets are positives under the teacher-forced GT prefix; feedback the next GT candidate in original order. Ordered/paired fields stay single-positive. No equivalence mining, unknown labels, random permutations, inference no-repeat mask, or EDGE-FACE mask.
- Feedback the actual selected candidate embedding, never the query vector.
Work in one pass
1. Inspect current local CCI code and identify reusable modules briefly.
2. Implement grammar/token registry, typed Pointer dispatch, <cref>, direct constructors, degree tokens, numeric slot names, contrastive loss, multi-list supervision, candidate feedback, result pruning, encoder/decoder/compiler/collator updates together.
3. Reuse existing CRS, Native, CandidateBank, UV-Net/GNN, Qwen, and producer pipeline. Do not rewrite upstream conversion.
4. Run a bounded real-record pilot covering changed interfaces and all operation families where representative records already exist. Run a small Qwen forward/backward smoke.
5. Prepare complete-record ACP 64-CPU shards/manifests and manual launch commands; prepare isolated AOSS publication/index merge. Do not launch ACP yourself.
6. Prepare local one-H100 micro-overfit config/command. Do not start 4DDP or production training.
Hard isolation
- Work only in user's local CCI and /mnt/afs/L202500475/.
- Do not touch the other PhD's CCI/AFS, /mnt/afs/260010167/, or the running 500K image+point-cloud training process.
- Do not interfere with the separate AOSS all-source PointCloud regeneration.
- Do not modify canonical CRS, Native, CandidateBanks, RGB/PointCloud, or original split indexes.
- Do not modify the active Integration Session/worktree/outputs.
- Do not start ACP jobs or GPU production training.
Minimal validation
Validate only the changed paths on a bounded real sample. No full OCC replay, full corpus audit, blanket hashes, repeated manifest scans, or defensive compatibility layers. If a rare variant is unsupported, filter the whole record and report the reason. Do not invent tokens or reopen the architecture.
Deliver
One commit; updated spec copied into the repo; code; bounded pilot evidence; filtering summary; ACP manifests and manual launch commands; local H100 micro-overfit config; concise blocker report if needed. Do not claim the full 500K is produced until user-launched jobs finish.