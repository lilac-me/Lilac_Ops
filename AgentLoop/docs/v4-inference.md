# AgentLoop V4 多轮推理优化

V4 使用同一个 `agentloop-infer-opt` 入口。外层 Agent 根据用户提供的启动脚本、允许调整的参数、设备、负载、精度、SLO 和预算准备配置。分阶段 Worker、部署管理器、独立精度检查、AISBench 和采集命令必须与现场实际安装版本对应。首次接入先在独占测试服务上做一次完整演练。不要把演示脚本接入实机账本。

## 先验证流程

在 AgentLoop 目录运行。演示使用独立进程和合成数据，不访问设备和模型 API。

```bash
E=plugins/ops/engine
D=$(mktemp -d)/demo
python3 "$E/tests/simulate_v4.py" --demo "$D"
cat "$D/run/summary.md"
cat "$D/run/wave-0003/opportunities.json"
python3 -m unittest discover -s "$E/tests" -p 'test_v4.py' -v
```

第一次测到图回退，接受图候选后重新采集。第二次发现 decode 算子，整网没有增益，恢复到图候选。第三次过滤重复实验，最后用当前版本与初始版本直接对照。模拟器生成的 config.json、runtime.json、observation.json、验证凭据和原始样本可作为协议示例。演示数值没有性能意义。

## 实机准备

1. 沿用 [CANNBot 双插件和项目初始化](v3-adaptive-pool.md#实机入口)。保留原版 Triton 和 Ascend C 验证链。确认设备和共享目录隔离、服务排空、启动停止及恢复命令。常驻服务由独立服务管理器托管，不能让子进程逃出命令组占用设备。Worker 上卡前要排空占用同一设备的服务，完成后恢复保留版本。跨机互斥由现场资源管理器落实。
2. 建立 [V3 格式的 contract.json 和 baseline.json](v3-adaptive-pool.md#三份输入)。manifest 必须能独立部署和恢复，固定源码、构建、模型、环境和启动参数。冻结请求、采样、精度协议和资源上限。总吞吐有业务约束时把 TTFT/TPOT 的 P99 上限写入 max_latency_ms。不要为了验收通过修改合同。初始服务自身必须通过精度、工作量和 SLO 检查。
3. 配置可信的站点命令。以下路径为待替换的本机示例。所有命令用 argv 数组，凭据走站点密钥管理。外层隔离模型、基线、验证器、账本和设备权限。任务文件只传数据，模型提案不能替换控制器命令。设备槽是调度标识，仍需 wrapper 或集群调度器硬隔离。
4. 先在小预算下跑一个配置实验、一个有真实输入和 reference 的算子实验、一个可重复的拒绝恢复实验。复核回滚后的实机部署、精度及进程，再放开多轮预算。缺少分阶段能力时继续使用 [V3 单轮](v3-adaptive-pool.md) 或 [V2 CLI](v2-system-first.md)。

### config.json

```json
{
  "initial_workers": 2, "max_workers": 6, "max_llm_concurrency": 4,
  "max_compile_concurrency": 2, "backlog_limit": 3, "timeout_seconds": 7200,
  "lock_dir": "/shared/agentloop/leases", "slots": ["isolated-service-group"],
  "convergence": {"max_trials": 12, "max_wall_seconds": 28800},
  "commands": {
    "graph": {"propose": ["/site/system-propose"], "verify": ["/site/system-verify"]},
    "kernel": {"propose": ["/site/kernel-propose"], "verify": ["/site/kernel-verify"]}
  },
  "v4": {
    "runtime": "/exp/runtime.json", "observe": ["/site/observe"],
    "max_waves": 6, "wave_size": 4,
    "model_root": "/workspace/vllm-ascend",
    "kernel_targets": ["decode.aclnnNorm"],
    "recipes": [{
      "domain": "graph", "target": "decode.graph.bucket",
      "hypothesis": "补齐高频档位能否减少回退导致的设备等待",
      "signal": "decode.fallback", "change": "graph", "verify_seconds": 90,
      "request": {"path": "/exp/graph.json", "sha256": "替换为实际文件摘要"}
    }]
  }
}
```

用 `sha256sum /exp/graph.json` 等命令取得摘要。下文的文件引用均包含绝对 path 和 SHA-256。配置与工作目录放在同一台可见文件系统上。propose、compile、verify 和 explore 的输入输出继续遵循 [分阶段契约](v3-adaptive-pool.md#调度和证据)。原版验证通过，且确有适用范围明确的局部性能证据时，verification.json 可增加 local_gain_verified=true。保留该分支的局部记录不会放宽整网门槛。

### runtime.json

```json
{
  "switch": {
    "restart": [["/site/drain-stop"], ["/site/start"]],
    "recapture": [["/site/recapture"]],
    "hot": [["/site/swap"]]
  },
  "inspect": ["/site/probe"],
  "ready_attempts": 30, "ready_interval": 2,
  "aisbench": ["/site/aisbench-frozen-workload"],
  "common_glob": "**/performance.json"
}
```

只保留已经验证过的模式。restart 必须可用。每条命令在独立空目录运行，环境变量 AGENTLOOP_INPUT 指向 input.json，AGENTLOOP_OUTPUT 指向产物目录。输入包含 manifest 和 contract 引用、slots、side、stage、mode、tag、acceptance_id 和本次 activation_id。每次切换命令必须可重入，支持从相同版本再次部署。单次阶段超时覆盖该阶段内所有切换、探测及测量。

- **部署**。默认重启。并行、PD、拓扑、布局变化需要重启，图配置允许在已支持的站点重新捕图。只有明确的 code/runtime 变更且形态不变才考虑热更。图重捕必须核实 Replay。baseline、恢复、A/A 与最终对照强制重启。
- **探测**。inspect 独立读取实机部署身份、设备执行记录与精度对照，向当前目录写 probe.json。尚未就绪时返回本次 activation_id 和 ready=false。就绪后写 activation_id、acceptance_id、deployed_candidate_sha256、device_hits、correctness_passed、runtime_evidence、correctness_evidence。重捕另需 replay_verified=true。配置 golden 时必须提供 token_ids。站点负责核实所有相关 rank 实际命中，禁止照抄期望摘要或把 Python capture 当成设备执行。失败可报告 V3 的 error 枚举。
- **测量**。站点命令实际运行无 profiler 的 AISBench，使用冻结请求、预热及采样协议。输出目录必须恰有一份匹配 common_glob 的原始 JSON 和同名 CSV。每次测量独立文件。控制器按 AB、BA 交替，每对都重验两个版本并读取原始数据。每组至少三对。控制器生成 pairs.json，核对部署、完整请求、Token 数、吞吐、尾延迟和文件身份。
- **验收**。A/A 先测同一保留版，两侧主指标速率的最大值除以最小值减一作为本次噪声下限。正式决策沿用 V3 中位速率比，必须正收益且达到合同阈值、基线波动和 A/A 下限，所有保护项通过。延迟类主指标先取倒数。只在最终组合与初始版的独立对照通过后报告整网收益。

### 从 Profiling 生成实验

observe 命令末尾自动追加 job.json 路径。输入含 parent、contract、observation_id、最近反馈和可选经验。先核实实机当前版本，采集后恢复非 profiling 状态。在本次目录写 observation.json。只输出实测成立的信号，空 signals 可正常收尾。下面展示格式，数字仅为示例。

```json
{
  "observation_id": "本次 job.observation_id",
  "parent_sha256": "当前实机对应的 job.parent.sha256",
  "contract_sha256": "job.contract.sha256",
  "evidence": {"path": "/exp/w01/trace-summary.json", "sha256": "实际摘要"},
  "signals": {
    "decode.fallback": {"duration_us": 1000, "waits": [[0, 200], [120, 250]], "hidden": [[0, 50]]}
  },
  "profiles": [{
    "rank": 0, "profile": "/exp/w01/rank0",
    "scheduler": {"path": "/exp/w01/index.json", "sha256": "实际摘要"}
  }]
}
```

- evidence 引用非空 JSON 原始证据或索引。waits 代表从依赖关系确认的消费者等待区间，hidden 表示其中可被其他工作覆盖的时间。两者用同一窗口内的相对微秒。控制器计算并集差，避免重复累加。无可靠依赖证据可只给实测计数，暴露占比和预估收益保持未知。累计 kernel 时间只提供捞热点的提示。
- profiles 可省略。提供时，控制器调用 infer_profile_analyze.py，按 scheduler 自动分离 prefill/decode/mixed。索引需含 kernel_details_sha256、ep_rank、source_rank 及 scheduler_ranges。可在 v4 配置 source_map 文件引用。每个 rank 单独分析，信号按 phase.name 汇总。kernel_targets 列出允许交给原版验证链的目标，显式 ["*"] 允许所有已路由项。也可以由可信 observe 直接提供 routes 数组，每项引用审定过的 request.json，signals 同时给出 phase.name。多个 rank 同一目标一轮只派一个 Worker，需核对其他 rank 的形状及覆盖。
- recipes 将信号映射到可执行假设。speedup 是预期局部加速倍数，只用于排序。priority 默认 1。方向并列时沿用八方向顺序。change 可用 topology、layout、graph、code、runtime、unknown。组合实验在 recipe 中加入 [exploration](v3-adaptive-pool.md#多步探索)，同域 commands 配置 explore。只有最终组合进入验收。配置变化后强制重新采集。
- 可在 v4 增加 `"advisor": ["/site/agent-plan"], "discover": ["graph","kernel"]`。此命令无设备，输入与 observe 相同，另含 observation 引用和 allowed_domains。按实测优先考虑消除多余计算、传输或切分，给出可证伪假设、预期收益及最低验证成本。输出 advice.json，含与 observation 相同的三个身份字段和 opportunities 数组。每项按 recipe 格式，必须引用已有信号、真实请求和许可方向。失败实验须给出实质变化的 revisit_evidence 文件引用才可重访。禁止把未审定模型输出当作可执行命令。
- 默认 standard、combination、open 权重分别为 70、20、10，可在 v4.weights 一并设置正整数。按已花费的设备槽秒除以权重优先分配，批内按预估成本预占。空闲份额可借用。预算控制提案和扩展，不中断已开始的安全恢复及最终复测。复盘、暂停和全局停止沿用 [原有规则](v3-adaptive-pool.md#默认路径与停止条件)。
- 跨任务经验可选。设置 v4.experience_dir 绝对路径和 v4.context 对象，后者至少含 model、topology、software、workload 四个稳定字符串，建议记录版本和负载指纹。只向同一上下文的 observe 和 advisor 返回最近 100 条摘要，不复用任何精度或部署凭据。

## 运行和恢复

```bash
E=plugins/ops/engine
R=/exp
python3 "$E/serial_acceptance.py" --ledger "$R/ledger" init \
  --contract "$R/contract.json" --baseline "$R/baseline.json"
python3 "$E/optimization_loop.py" --config "$R/config.json" \
  --ledger "$R/ledger" --run "$R/run-01" --dry-run
python3 "$E/optimization_loop.py" --config "$R/config.json" \
  --ledger "$R/ledger" --run "$R/run-01"
cat "$R/run-01/summary.md"
```

init 只做一次。dry-run 仅静态检查，不启动命令或占用预算。实际执行从 A/A 到最后复测都持有同一组租约。每次使用新 run 目录，延续原 ledger 的次数、时间、轮数和历史。summary.json 包含最终结论，逐轮查 opportunities.json、plan.json、events.jsonl、feedback.json 和任务目录。EXHAUSTED 表示没有可运行假设。FINAL_REVIEW_REQUIRED 表示最终对照未通过，保留当前隔离版本供排查，不可上线。FAILED 先看失败原因和恢复凭据。QUARANTINED 或遗留 .busy 先按 [事故恢复流程](v3-adaptive-pool.md#恢复与下一轮) 核对设备、进程、账本和实际服务，不能直接重发。

账本空闲时可单独部署初始版或保留版并执行冒烟。该操作不修改接受历史，下次探索仍从 incumbent 重新部署。以下命令会实际切换隔离服务。

```bash
python3 "$E/optimization_loop.py" --config "$R/config.json" \
  --ledger "$R/ledger" --run "$R/restore-01" --restore initial
```

将 initial 换为 incumbent 可恢复当前保留版。部署包、源码 commit 和启动脚本由对应站点 Worker 放入可独立还原的 manifest，控制器不会向模型仓库自动推送代码。
