# AgentLoop V3 动态 Worker 池

面向隔离的 vLLM-Ascend 推理实验。继续用 `agentloop-infer-opt`。Codex 从实际瓶颈挑选有证据的任务，DeepSeek 独立探索。每轮显式核定任务清单，可有多个同领域 Worker，不固定 Top-3。新的瓶颈由 Codex 更新下一轮清单，运行中的调度器不会生成未经核定的实验。

## 先在本机走一遍

在 AgentLoop 目录用 Linux、Python 3.9+ 标准库执行。每次使用新的输出目录。

```bash
ENGINE=plugins/ops/engine
DEMO=$(mktemp -d)/demo
python3 "$ENGINE/tests/simulate_pool.py" --demo "$DEMO"
cat "$DEMO/wave/result.json"
cat "$DEMO/wave/events.jsonl"
python3 -m unittest discover -s "$ENGINE/tests"
```

演示用独立 Python 子进程模拟 8 个任务、6 个初始会话、2 个编译位、2 个设备槽。预期 7 次模拟 ACCEPT、1 次模拟 ROLLBACK。所有报告都是合成数据。**禁止在真实账本、真实配置或实机验收中使用测试适配器。**

## 实机入口

1. 在当前 V3 分支安装。沿用 [CANNBot 双插件初始化](v2-system-first.md#初始化cannbot-两次-initsh--agentloop-一次-initsh) 的前两步。第三步用当前 checkout 的 `bash init.sh project codex /path/to/vllm-ascend`。如已有 V2 链接，优先在原 checkout 切换分支，或使用新的目标项目。init 不覆盖不同路径的已有 Skill。
2. 先核对拓扑、模型、精度、环境和授权范围，冻结真实工作负载与验收指标。已有配置作为实测起点。按瓶颈选择方向，算子任务使用当前真实 Shape。核实本机 DeepSeek、CANNBot、隔离部署和 AISBench 的实际命令。只提供 V2 一体式 CLI 时继续用 [原版批调度入口](v2-system-first.md)，整段 CLI 占用独立槽。不可把需要上卡的 CLI 作为无设备提案命令。
3. 在隔离目录建立账本。初始 manifest 要能还原真实服务，主指标、请求、输入输出量和 SLO 取自同一组基线。仅首次执行 init。运行前核对 dry-run，移除该选项才执行适配器。dry-run 校验计划、资源和文件，无法验证适配器、服务或设备可用性。

```bash
ENGINE=plugins/ops/engine
ROOT=/absolute/path/to/experiment
python3 "$ENGINE/serial_acceptance.py" --ledger "$ROOT/ledger" init \
  --contract "$ROOT/contract.json" --baseline "$ROOT/baseline.json"
python3 "$ENGINE/serial_acceptance.py" --ledger "$ROOT/ledger" status
python3 "$ENGINE/adaptive_pool.py" --ledger "$ROOT/ledger" \
  --config "$ROOT/config.json" --plan "$ROOT/plan.json" --run "$ROOT/wave-01" --dry-run
```

### 三份输入

`contract.json` 包含实验的完整冻结约束，下面只展示额外的 AISBench 部分。限值仅为格式示例。在线与 Batch 请分开建账。主指标可选 output_token_throughput、request_throughput 或 ttft/tpot/itl/e2el 的 average/p99 毫秒值，延迟自动取倒数。仅生成一个 Token 时无 TPOT/ITL。可在 aisbench 内增加 `golden`，值为包含绝对 path 和 sha256 的文件引用。该 JSON 将每个样本 ID 映射到完整 Token ID 数组，启用后逐样本、逐 Token 严格检查。未配置时由可信独立适配器执行已冻结的精度协议。

```json
{
  "aisbench": {
    "requests": 64, "input_tokens": 131072, "output_tokens": 8192,
    "pairs": 3, "primary": "output_token_throughput",
    "max_latency_ms": {"ttft_p99_ms": 800, "tpot_p99_ms": 60}
  }
}
```

`config.json` 用已授权的并发上限。例中仅提供 kernel 域，按实际任务添加其他域的命令映射。可添加有适配器的系统领域，统一使用全组验证。CANNBot 算子请求仍走 kernel。路径须替换为本机可信适配器，仓库没有预设私有 CLI 参数。命令为 argv 数组，不经过 shell。凭据通过环境或平台密钥管理传入，不写入计划。每个命令可使用同一入口按 stage 分流。

```json
{
  "initial_workers": 8, "max_workers": 32, "max_llm_concurrency": 16,
  "max_compile_concurrency": 4, "backlog_limit": 8, "timeout_seconds": 7200,
  "slots": ["npu0", "npu1", "npu2", "npu3", "npu4", "npu5", "npu6", "npu7"],
  "lock_dir": "/shared/agentloop/leases",
  "commands": {
    "kernel": {
      "propose": ["/opt/adapters/deepseek-propose"],
      "compile": ["/opt/adapters/offline-compile"],
      "verify": ["/opt/adapters/cannbot-verify"],
      "probe": ["/opt/adapters/deploy-probe"],
      "measure": ["/opt/adapters/aisbench-pairs"],
      "rollback": ["/opt/adapters/restore"]
    }
  }
}
```

`plan.json` 的 parent_sha256 和 contract_sha256 分别取 status 中 incumbent.sha256 和 contract.sha256。一个 task 对应一个可验证的假设，target 用同一命名规则标识冲突点。一次提交多个对象即可。kernel request 沿用 infer_profile_analyze.py 的真实 request.json。系统任务的 request 是专项适配器读取的非空 JSON，应提供目标源码、证据路径、可改变量、回退方案和约束。

```json
{
  "parent_sha256": "<incumbent.sha256>",
  "contract_sha256": "<contract.sha256>",
  "tasks": [
    {"task":"wave01_decode_04", "domain":"kernel", "target":"decode.layer04.norm",
     "priority":2, "verify_seconds":30, "changes_execution_shape":false,
     "request":"/absolute/path/to/decode/requests/task_004/request.json"}
  ]
}
```

| 领域 | 主控需要给 Worker 的证据 |
|---|---|
| parallel | 物理拓扑、并行约束和可复现基线，执行形态变更必须标 true |
| host / scheduler | 下发间隔、同步、请求队列、Batch 和抢占记录 |
| graph | ACLGraph 档位、回退与 Replay 命中证据 |
| kernel | 原版 CANNBot 路由、真实 Shape、dtype、输入、reference 和调用模式 |
| communication / multi_stream | 跨 Rank 等待、HCCL 路径、流依赖、未掩盖区间 |
| pd / pd_disaggregation | 混部干扰、两阶段负载、KV 传输与排队时间 |
| pooling / memory | KV 水位、复用距离、命中率、回收与搬运成本 |
| spec_decode | 草稿和校验耗时、接受率、每轮有效输出量 |

## 默认路径与停止条件

默认 `proposal_order` 为 `roadmap`。按[优化原则](../skills/agentloop-optimization-principles/SKILL.md#默认优化路径)从已有证据生成计划。先考虑并行 → 下发 → 图 → 计算 → 通信 → PD → 池化 → 投机。表中同一行的领域共享复盘和暂停计数，调用命令仍按各自的 domain 配置。可以增加其他方向。调度器只消费计划内的任务，不自动生成任务或要求八项全跑。

选择提案时优先考虑无需复盘的方向，再按 priority（默认 1）、本轮该领域最近 6 次验收或失败情况和在途数评分。同分时先选当前版本下还没有负结果的方向，再按默认顺序选择。例如 trace 表明解码频繁回退到 eager，可以提高 graph 的 priority 直接试验。热更新后用新 trace 判断需不需要回访。若显式选择 `adaptive` 则只按原有评分选提案，`listed` 则按计划顺序提案。去重、暂停和全局停止适用于三种模式。

在 config.json 顶层按需加入以下字段。前三个数为可调的默认值，后两个仅示例，不设时没有相应的总量上限。所有值须为正整数，review_after 不得超过 suspend_after。根据用户预算提前收紧，提前预留验收和清理时间。

```json
{
  "proposal_order": "roadmap",
  "convergence": {
    "review_after": 3,
    "suspend_after": 5,
    "stop_after": 20,
    "max_trials": 100,
    "max_wall_seconds": 28800
  }
}
```

| 触发条件 | 行为 |
|---|---|
| 同一方向累计 3 次负结果 | 加入 review。默认模式下，其他未进入复盘的方向优先提案和排队验证。 |
| 同一方向累计 5 次负结果 | 暂停该方向，跳过的任务标记 DOMAIN_SUSPENDED。 |
| 连续 20 个任务没有整网 ACCEPT | 返回 NO_PROGRESS，停止派发新阶段，归档剩余假设和局部成果。 |
| 达到 max_trials | 新提案标记 TRIAL_LIMIT。已启动的任务仍可完成。 |
| 首次启动至今达到 max_wall_seconds | 返回 WALL_CLOCK_LIMIT，停止派发新阶段。跨轮等待也计时。正在执行的阶段（含整条多步验证或整网接入与回滚）允许收尾，单条命令仍受 timeout_seconds 限制。 |

- 同一实验跨轮复用 ledger。控制器维护 `search_progress.json`，每次启动提案扣一次总次数。一次多步探索按一个假设计数。ROLLBACK、RETAIN_LOCAL_ROLLBACK 和主动终止假设的 STOPPED 计入方向负结果。FAILED 和 ABORT 计入全局未采纳次数，修复工具后仍可重试。ACCEPT 更新保留版本，清零当前版本的负结果、去重记录和连续未采纳次数。总次数与起始时间保留。
- 重复的负结果会标记 DUPLICATE。判断依据为 domain、target、request 内容（忽略顶层 output_dir）和 exploration，改任务名或调整优先级无效。使用稳定的 target 与新任务 ID。调度器不判断语义等价。重做已否定或暂停的点时，在 task 中加 `"revisit_evidence": "/absolute/path/to/new_trace_summary.json"`。提供非空 JSON 对象，说明哪项实测改变了原判断。按文件散列识别新证据，同一方向已用于负结果的证据无法再次解锁。主控负责核实证据的相关性，回访仍受全局预算限制。
- 先用 `--dry-run` 看 stop、blocked 和 progress，不消耗预算。实跑后查看 result.json 的 tasks 与 progress。untried 仅列出当前版本还没有负结果的默认方向，可能包含不适用项。出现 REVIEW_REQUIRED 时检查被跳过的任务，按有效证据换方向或收尾。更换 run 目录不会清零账本。不要为了绕过限制重建 ledger。

## 多步探索

如果一个改动释放的资源要到下一步才产生收益，可以把相关步骤放进同一个任务。比如峰值显存限制了降低 TP 的尝试，可以先缩减低频图档释放图池空间，再减少切分并重建图。第一步可能带来 eager 回退。用真实负载观察未掩盖通信、KV 容量、图命中、吞吐和尾延迟，判断整组改动是否值得保留。独立改动仍然可以单测。

下面是 plan.json 中一个可选任务。由 Agent 根据证据提出假设，按预算列出本次步骤。这里的两个步骤只用于说明调用方式。

```json
{
  "task": "wave02_sharding", "domain": "parallel", "target": "decode.tp_graph",
  "request": "/absolute/path/to/sharding.json", "changes_execution_shape": true,
  "exploration": {
    "hypothesis": "减少图池占用后能否用更小的 TP 降低未掩盖通信",
    "steps": ["缩减低频图档，保留正确的回退路径", "切换至 TP4×DP2 并按实测 Shape 重建图"]
  }
}
```

- 一个分支代表一次隔离实验，复用提案和可选编译。为该域在 commands 配置可信的 `explore` 命令。对带 exploration 的任务，它代替普通 verify，每步调用一次，并在整个分支验证期间独占设备组。适配器负责隔离工作树和服务、重新构建与清理，不可改写保留版本。单步任务仍走原有 verify。
- 每步 job.parent 指向最新保留版本。job.branch 含 id、index（从 1 开始）、count、change、input 和 input_sha256。首步 input 是 parent，后续 input 是上一步的累计 candidate.json 文件引用，previous_verification 提供该步验证结果与测量依据。每步产出**可独立恢复的累计 manifest**，同时执行原版验证并按 verify 契约生成 verification.json。其 parent_sha256 始终绑定当前保留版本。若涉及算子，按新 Shape 和后端重新核实原版 Verify/Benchmark。
- 在 verification.json 增加 branch 对象，原样返回 id、index、count、input_sha256，另给出布尔值 cleanup_passed、resources_passed、workload_passed、slo_passed 和实测正向速率 rate（延迟取倒数）。声明 changes_execution_shape 时另附 shape_evidence，引用该步测到的非空 JSON，含绝对 path 与 sha256。记录原始证据。验证器和性能工具需真实执行且通过，允许中间速率低于保留版。任何硬约束失败都停止分支，无法确认清理或步骤身份时隔离设备。
- 如果实测已经否定了假设，例如图池缩减后仍没有足够显存，Agent 可在通过检查的中间步骤返回非空 branch.stop_reason。调度器标记 STOPPED 并保存原因，不再执行余下步骤，不进入验收。它不表示性能收益。
- 中间产物只供下一步使用。每步结果写入任务目录的 exploration-*.json。只有最终组合进入原有 probe、measure 与单 Writer 决策。多步任务的 pairs.json 必须额外提供实测 baseline_sha256，等于 job.parent.sha256。严禁用较慢的中间态作分母。未通过就恢复原保留版。父版本改变时重建整条验证链，禁止复用上轮步骤凭据。
- 每步耗时受单条命令超时约束。按用户预算控制分支长度。执行策略由适配器根据真实能力选择，支持时可热更新，图变更检查重捕和 Replay，拓扑变化走隔离重启。调度器不直接实现 vLLM 热替换。

在 AgentLoop 目录运行 `python3 -m unittest discover -s plugins/ops/engine/tests -p 'test_exploration.py' -v`，可离线验证中间退化、最终反超、错误对照、失败恢复和隔离。模拟速率只用于检查决策逻辑。

## 调度和证据

- 并发提案上限取 max_workers 与 max_llm_concurrency 的较小值。设备有余量且无排队工作时按完成事件或 5 秒检查增加并发，积压达到 backlog_limit 时减半并暂停新提案。不会杀掉在途会话。设备验证在同一复盘优先级内按预计秒数减已等待秒数排序，verify_seconds 默认 60。整网验收继续按已验证队列串行执行。
- propose 和可选 compile 无设备。普通 kernel verify 占单槽，系统 verify 和整网接入到恢复独占全部槽。整网待验收时先排空在途设备任务。无设备隔离时只声明一个代表整个资源组的槽。租约是逻辑标识，wrapper 必须落实设备可见性、工作树隔离、服务排空与清理。整网服务常驻占用的卡不能同时给单测。V3 本地控制器在同一 lock_dir 按槽名互斥，跨机器须接入外部资源管理器。
- 每条命令最后追加绝对 job.json 路径，当前目录是独立尝试目录。输入含 task、domain、stage、target、workspace、slots、request、contract、proposal_parent 和当前 parent。文件引用均为 path 与 sha256。环境中 AGENTLOOP_RESOURCE_SLOTS 是 JSON 数组，单槽另传 AGENTLOOP_RESOURCE_SLOT。由可信 wrapper 隔离只读基线、模型、测试器、Golden 与账本。每个会话落在独立 workspace，避免后台进程脱离进程组。
- 各适配器在当前目录产出以下文件。外部命令必须在阶段完成后退出，服务生命周期可交由独立服务管理器负责。退出码 0 只允许进入产物检查。

| stage | 产物与要求 |
|---|---|
| propose / compile | propose.json 或 compile.json，非空，记录补丁、构建产物与散列。后续 job 同名字段提供这些文件的引用。 |
| verify | candidate.json 和 verification.json，沿用 [V2 验证凭据](v2-system-first.md)。算子先原版 Verify 后 Benchmark，系统候选走对应专项正确性和性能工具，保留证据。proposal_parent 过期时基于 parent 重新接入与验证，必要时重建。不得仅替换摘要。 |
| probe | 按 job.candidate 在隔离环境部署。probe.json 需包含 acceptance_id、deployed_candidate_sha256、device_hits、correctness_passed、runtime_evidence、correctness_evidence。若设置 golden，另传 token_ids。实际设备命中须排除仅 Python capture 命中。零命中、精度失败或异常会跳过压测并触发恢复。 |
| measure | 从同一对真实部署交错重复压测，按合同生成 pairs.json 和同目录各自独立的 AISBench JSON/同名 CSV。压测完成需保持候选处于可确认部署状态。 |
| rollback | 按 job.rollback 还原 parent，完成冒烟。rollback.json 需绑定 task、acceptance_id、rejected_candidate_sha256、decision_report_sha256、restored_deployment_sha256 和 smoke_correctness_passed。 |

pairs.json 的最小格式如下。每一对都要满足成功请求和 Token 工作量检查，每个候选样本都必须通过延迟上限。实际部署、采样、设备执行证据和额外业务约束仍由可信适配器核实。

```json
{
  "acceptance_id":"<job.acceptance_id>",
  "deployed_candidate_sha256":"<job.candidate.sha256>",
  "whole_model_correctness_passed":true,
  "pairs":[
    {"baseline":"b1.json","candidate":"c1.json"},
    {"baseline":"b2.json","candidate":"c2.json"},
    {"baseline":"b3.json","candidate":"c3.json"}
  ]
}
```

## 恢复与下一轮

查看 run 目录的 events.jsonl、result.json 和 ledger 中的 acceptance_state.json。只有 ACCEPT 才前移 incumbent。其余已排队候选按需 revalidate，已生成的提案复用原产物，最终结论须绑定新 parent。若通过的候选改变 topology、图、Shape 或缓存布局，标记 changes_execution_shape 为 true，调度器返回 REPROFILE_REQUIRED，停止新派发，收齐在途 CPU 产物。外层重新采集并审定新计划、新任务 ID，合同变化时另建账本。

进程组清理不确定、控制器中断或回滚未确认时保留 .busy 标记。先确认本次进程、设备和服务实际状态。仍为 ACTIVE 时使用 `serial_acceptance.py --ledger DIR abort --report FILE`，报告需含当前 task、acceptance_id、contract_sha256、baseline_sha256、candidate_sha256、reason（例如 INTERRUPTED）和非空 evidence。执行真实恢复和冒烟后用 confirm-rollback 提交恢复凭据。核实原控制器已退出、资源已回收、账本可继续后，仅清理内容指向此次 run 的 .busy 标记，保留 .lock 文件。不要跳过恢复直接重发。返回码 0 表示本轮完成或 dry-run 成功，2 时检查 result.json 中的失败、重采或[停止原因](#默认路径与停止条件)，异常中断时先检查隔离状态。
