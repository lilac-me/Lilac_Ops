# AgentLoop V2：先系统配置，后 Top-K 算子并行优化

## 目标与当前实现范围

从 `agentloop-infer-opt-lite` 派生，沿用原版 CANNBot 数值实现和 verify/benchmark，不复制 `model-infer-optimize` 全局 SOTA workflow。新增：
- `agentloop-infer-system-opt`：系统优先的 Skill 编排规范和 CANNBot atomic Skill 适配契约。
- `dispatch_operator_batch.py`：多个已核定算子任务并发派发；按任务隔离选择锁、会话输出和产物。
- 原有单任务 `dispatch_operator_tasks.py` 默认语义不变；仅 batch 显式启用 task 级选择。

**不代表已实现**：任意模型的自动并行网格搜索、CANNBot model-infer 原子 Skill 的通用 CLI 安装适配、自动补丁接入、真实 NPU 设备级硬隔离、自动 AISBench 完整回归。上述仍按实际安装与后端由外层 Agent 驱动，并需要实机验证。

## 真实执行顺序

1. 固定模型、资源、拓扑、负载、SLO，基线 AISBench（正式计时关闭 profiler）。
2. 若并行策略未锁定，使用安装版本中已核验的 CANNBot parallel-analysis/impl 分析和试跑 TP/EP/DP 等可行组合；用真实负载收敛。无需全量穷举。
3. 在选定切分下分析 Graph 命中、Stream 依赖/Overlap 和调度；视证据调用原子 graph-mode、multi-stream、perf-breakdown；每轮只改一个系统变量。
4. 冻结配置后重新采集真实 prefill/decode/mixed 的 shape、dtype、layout、执行频次。生成并核验 `requests/task_*/request.json`；只保留输入/reference 已具备、互相独立的 Top-K。
5. 每个 DeepSeek Worker 通过现有 wrapper 调用原版 CANNBot，分别迭代单个算子、运行原版 verify/benchmark；各自目录，不允许改共享模型。
6. 完成者仍是 `CLI_COMPLETED_UNVERIFIED`，由 Agent 验证产物、数值、真实调用路径和局部性能。隔离集成后用同配置 AISBench 测阶段与整网；按有效 phase/shape/mode 保留。
7. 并行策略或 graph 形态变更后，旧算子加速不能自动沿用。更新 Profiling/contract 才进入下一轮。

## 初始化：CANNBot 两次 init.sh + AgentLoop 一次 init.sh

下方是 **Codex 项目级安装**。上游 CANNBot 的插件目录可能随版本迁移（尤其 Ascend C），因此首先锁定实际 checkout 版本、定位插件目录，核对各插件 `bash init.sh --help`，**不可猜测旧目录**。两次 CANNBot 初始化均安装到同一个目标 vLLM-Ascend 项目；AgentLoop init 只注册自身 Skill，不能替代前两次。安装器可能修改目标项目的 `AGENTS.md` 等指引文件，安装前备份并检查 diff，防止覆盖 V2 约束。

```bash
# 0) 已有真实推理工程，替换为其绝对路径
export MODEL_ROOT=/absolute/path/to/vllm-ascend
test -d "$MODEL_ROOT" || exit 1

# 1) 拉取 CANNBot 官方仓，按实际版本定位两个插件
git clone --recurse-submodules https://gitcode.com/cann/cannbot.git
git clone https://gitcode.com/cann/cannbot-skills.git
export CANNBOT_ROOT="$(cd cannbot && pwd -P)"
export CANNBOT_SKILLS_ROOT="$(cd cannbot-skills && pwd -P)"
git -C "$CANNBOT_ROOT" rev-parse HEAD
git -C "$CANNBOT_SKILLS_ROOT" rev-parse HEAD

# 2) 找到实际安装器：不要默认为历史路径长期有效
find "$CANNBOT_ROOT" "$CANNBOT_SKILLS_ROOT" \
  -path '*/triton-op-generator/init.sh' -o \
  -path '*/tilelang2ascendc-ops-generator/init.sh'

# 将发现的实际目录填入（以当前 checkout 为准）
export TRITON_PLUGIN_DIR=/absolute/path/to/triton-op-generator
export ASCENDC_PLUGIN_DIR=/absolute/path/to/tilelang2ascendc-ops-generator
test -f "$TRITON_PLUGIN_DIR/init.sh" && test -f "$ASCENDC_PLUGIN_DIR/init.sh" || exit 1

# 第一次：CANNBot Triton 插件（核对支持 codex 和目标目录语法）
(cd "$TRITON_PLUGIN_DIR" && bash init.sh --help)
(cd "$TRITON_PLUGIN_DIR" && bash init.sh project codex "$MODEL_ROOT")

# 第二次：CANNBot Ascend C 插件（核对当前 checkout 支持 codex）
(cd "$ASCENDC_PLUGIN_DIR" && bash init.sh --help)
(cd "$ASCENDC_PLUGIN_DIR" && bash init.sh project codex "$MODEL_ROOT")

# 3) AgentLoop 自身 init：第三次，不代替上述两次
git clone --single-branch -b agentloop-infer-opt-v2 https://github.com/lilac-me/Lilac_Ops.git AgentLoop-V2
export AGENTLOOP_ROOT="$(cd AgentLoop-V2/AgentLoop && pwd -P)"
bash "$AGENTLOOP_ROOT/init.sh" project codex "$MODEL_ROOT"

# 4) 检查注册结果及工作区变更
ls -l "$MODEL_ROOT/.agents/skills/" 
git -C "$MODEL_ROOT" status --short
cd "$MODEL_ROOT" && codex
```

**注意：** 某些已发布的 Ascend C 快速入门只列出 Claude/OpenCode/Trae/Cursor 等工具，较新版本有插件迁移。若当前 `init.sh --help` 未列出 `codex`，不要强行执行上面的第二次 Codex 安装；按该版本明确支持的安装方式处理，并确认 DeepSeek/Agent CLI 实际能发现插件。Triton 安装器可能拉取知识库或依赖，断网时也不能假设安装成功。需要记录安装结果与插件版本。

提示词：使用 agentloop-infer-opt（V2）。先按 agentloop-infer-system-opt 基于当前真实负载收敛 TP/EP/DP、Graph 与 Multi-Stream，冻结目标配置后采集真实 Prefill/Decode Shape 并建立 Top-K 任务池；使用多个独立 DeepSeek/CANNBot Worker 在隔离环境探索，原版 verify 与 benchmark 全过才由 Codex 逐点集成，以 AISBench 验证 TTFT/TPOT/吞吐与精度；最终保留可复现的整网组合。

## Top-K 并行派发（高级调试入口）

先用既有 `infer_profile_analyze.py` 生成同一个 run 下的任务目录，并人工/Agent 核实每个 `request.json` 的实现路由、真实数据/reference/基线。调度器不会自动生成任务、配置模型或替代插件。

```bash
cd /path/to/Lilac_Ops/AgentLoop
python3 plugins/ops/engine/dispatch_operator_batch.py \
  --run /path/to/analysis_run \
  --config /path/to/cannbot-cli.json \
  --task task_000 --task task_001 --task task_002 \
  --max-workers 2 --slot npu-pool-0 --slot npu-pool-1
```

`--slot` 是**外部已预留的独占资源槽标识**，由真实 Agent CLI wrapper/资源管理器解释并完成 NPU 映射；程序仅向子进程传 `AGENTLOOP_RESOURCE_SLOT`，**本身不隔离 NPU**。若未实现资源隔离，请设 `--max-workers 1 --slot serial`，避免多个 benchmark 同卡互相影响。跨 batch 或跨进程对相同资源槽的租约也需要外部管理。

`batch_dispatch_v2.json` 汇总每个候选的独立 `dispatch.json` 路径；退出码 0 只说明所有 CLI 正常完成，不代表精度、性能、graph 命中或整网收益达标。现有 `dispatch_operator_tasks.py` 单任务入口仍保持每 run 一个候选的限制。多个 batch 在同一个 run 上不能同时操作同名 task。

## CANNBot 系统原子能力：先核版本再接入

首批尝试 `model-infer-perf-breakdown`、`model-infer-parallel-analysis`（必要时 impl）、`model-infer-graph-mode`、`model-infer-multi-stream`。项目**没有 vendoring** 这些上游源码，也没有猜测 CLI。请在实际 CANNBot 安装目录核对 `SKILL.md` 和脚本契约后由外层 Agent 调用。版本不符时输出缺项，保持现有模型原路径；绝不以“调用成功”冒充优化完成。


## 串行整网验收（V2 增量 Accept / Rollback）

优化阶段可以多 DeepSeek 并行产生候选；**集成与 AISBench 验收必须单 Writer 串行执行**。外层 Agent 负责在隔离服务中实际接入候选、运行原版 Verify/Benchmark、运行 AISBench、确认服务版本与回滚；账本工具只负责校验凭据、决策和原子状态持久化，不自动打补丁、重启或宣称验证通过。

`serial_acceptance.py` 状态机：`QUEUED → ACTIVE → ACCEPT / RETAIN_LOCAL_ROLLBACK / ROLLBACK`。后两者强制进入 `rollback_required`，并在收到实际恢复版本与 smoke 精度确认后，才允许开始下一候选。若局部优化正收益但整网没有确认收益，保留候选产物供后续复用，**不**将它加入当前整网基线。只有整网收益超过实测波动、精度通过及 SLO/请求数/token 工作量等保护指标全通过，才能 ACCEPT。接受之后下一候选必须以更新后的 incumbent 为父版本重新验证，否则会被拒绝，避免 stale baseline。

示例（必须由外部 Agent 准备**真实**且不可变的文件）：

```bash
cd AgentLoop
ENGINE=plugins/ops/engine/serial_acceptance.py
python3 "$ENGINE" --ledger /path/to/accept-ledger init \
  --contract /path/to/frozen-workload.json --baseline /path/to/baseline-manifest.json

python3 "$ENGINE" --ledger /path/to/accept-ledger enqueue \
  --task task_000 --candidate /path/to/candidate-manifest.json \
  --verification /path/to/verification-receipt.json

python3 "$ENGINE" --ledger /path/to/accept-ledger begin --task task_000
# 外层 Agent: 在隔离服务实际接入候选，检查 graph/eager 命中、精度并跑三对 AISBench
python3 "$ENGINE" --ledger /path/to/accept-ledger decide --report /path/to/aisbench-comparison.json
# 若返回 rollback_required：外层实际恢复 incumbent、进行 smoke 检查并生成凭据
python3 "$ENGINE" --ledger /path/to/accept-ledger confirm-rollback \
  --receipt /path/to/rollback-receipt.json
```

`verification-receipt.json` 必须绑定 `contract_sha256`、`parent_sha256`、`candidate_sha256`，并包含布尔值 `original_verifier_passed`、`original_benchmark_passed`、`runtime_mode_verified`、`integration_correctness_passed` 均为 true，且提供非空 `verifier_artifacts`、`benchmark_artifacts` 引用。CLI 完成状态不等于这些条件。

`aisbench-comparison.json` 必须绑定上述契约/父版本/候选摘要，并提供 `acceptance_id`、`deployed_candidate_sha256`、`baseline_rates` 和 `candidate_rates`（**至少三对**，正向速率如总 output tokens/s，延迟必须先明确转成倒数且口径保持一致）、`whole_model_correctness_passed`、布尔 `guards`（含用户约定的 SLO、请求成功率、tokens 等），可选 `local_gain_verified` 和 `threshold`。工具对中位数正收益、基线波动与门槛做保守判断。外层必须先独立核对原始 AISBench JSON/CSV、请求数、tokens、重复性及部署版本，禁止凭手写布尔值当作真实测量。

若拒绝，`rollback-receipt.json` 必须绑定当前 `task`、`acceptance_id`、`rejected_candidate_sha256`、`decision_report_sha256`，并含 `restored_deployment_sha256`（等于当前 incumbent）及 `smoke_correctness_passed: true`。三个 JSON 摘要和实际二进制/部署一致性是外层 Agent 的责任；当前凭据只能校验字段和文件 SHA，**不能独立证明设备确实运行对应代码**。

源码与逻辑测试：
```bash
python3 -m unittest discover -s plugins/ops/engine/tests -p 'test_serial_acceptance.py'
```


### V2 修复：候选重验证、不可重放回滚、设备槽隔离

**候选在 B0 生成但 B1 已 ACCEPT：** 不要求 DeepSeek 无条件重新开始优化；外层先将候选重新接入到 B1 的隔离环境、完成受影响的 Verify/Benchmark/模式与兼容性验证，然后提交**新的独立验证文件**。如果合入后的候选 Manifest/二进制发生变化，同时传新的 `--candidate`。禁止只修改 `parent_sha256` 就把旧结果冒充为新验证。

```bash
python3 plugins/ops/engine/serial_acceptance.py \
  --ledger /path/to/accept-ledger revalidate \
  --task task_001 \
  --verification /path/to/task_001_verified_against_B1.json \
  --candidate /path/to/task_001_rebased_candidate.json

python3 plugins/ops/engine/serial_acceptance.py \
  --ledger /path/to/accept-ledger begin --task task_001
```

`--candidate` 可省略（候选产物确实没有改变时）。`revalidate` 仅允许 QUEUED 且没有进行中的验收/回滚；会核对本次合同和**当前 incumbent**、候选 SHA、原版 verifier/benchmark、运行模式与集成精度凭据，旧凭据保留在 history 中。

**回滚防重放：** `begin` 为每次验收生成随机 `acceptance_id`。AISBench report 必须包含此 ID，且必须对应本次部署 Candidate 和当前 Incumbent。拒绝后，`confirm-rollback` 的凭据须同时包含：
`task`、`acceptance_id`、`rejected_candidate_sha256`、`decision_report_sha256`、`restored_deployment_sha256`、`smoke_correctness_passed: true`。
旧候选的回滚凭据不能用于另一次验收。外层仍负责真正执行服务恢复，记录恢复证据不能替代设备实测。

**超时设备槽保护：** CANNBot CLI 在独立 process group 中运行。完成、失败或超时后，runner 会清理并检查进程组，必要时先 TERM 后 KILL；如无法确认清理完成，将返回 `UNSAFE_PROCESS_REMAINS` 且 `slot_safe_to_release=false`，batch 停止继续发放资源槽并将等待任务标记 `SKIPPED_RESOURCE_QUARANTINE`。这是单个本地批次内的 fail-closed 保护；如果子进程通过 `setsid` 脱离进程组、运行在另一节点或存在跨进程共享资源池，必须使用 cgroup / 容器 / 集群资源管理器强制回收，不能仅依据本地 PGID 判定全系统资源安全。

这三项均属于状态机/本机调度保护，不意味着已经完成真实 AISBench 自动执行或实际 NPU 资源硬隔离。
