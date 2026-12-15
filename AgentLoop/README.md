# AgentLoop Training Optimization

本分支是独立的大模型训练系统优化工程，支持 Megatron 与 FSDP/FSDP2（不绑定具体 FSDP 框架）。训练调优走一个总入口，按六个领域执行。

## 快速开始

在**训练代码仓根目录**运行以下命令。这里用 Codex 举例。使用 Claude Code 或 OpenCode 时，将 `codex` 换成 `claude` 或 `opencode`。

```bash
git clone --single-branch --branch agentloop-train-opt-lite https://github.com/lilac-me/Lilac_Ops.git ../AgentLoop-Train
bash ../AgentLoop-Train/AgentLoop/init.sh project codex "$PWD"
```

如果已有该分支的本地副本，直接用它的 `AgentLoop/init.sh` 执行第二步。初始化会创建项目级符号链接，保留原仓库目录，遇到同名冲突会停止。随后在训练项目里新开 Agent 会话，调用 `agentloop-train-opt`。

### 第一次体验

把下面的尖括号内容替换为实际值。启动脚本或 trial 已给出权重、数据和配置时，可以直接引用。无需提供热点或预选并行方案。

> 使用 agentloop-train-opt，从〈训练启动命令或可访问的 trial〉开始，使用真实权重和数据，序列长度〈全局 token 数或 K 后缀〉，资源〈卡型、卡数和可用时长〉，目标〈提升有效吞吐或指定步时〉。守住〈项目精度和显存约束〉。先验证显存和真实更新，再从简单可行的布局出发，检查卸载和分块。定量分析计算、通信总耗时、未掩盖通信和 Free，自动选择领域 Skill，复扫计算热点，组合优化并验收。交付可读启动命令、完整原生采集目录、逐步精度和可复现的对照结果。

只想试诊断时，提供已有的完整 `ASCEND_PROFILER_OUTPUT` 路径并说明“仅分析，不启动训练”。没有实际复测时只报告诊断证据和待验证项。全流程需要 Agent 能访问训练代码、设备或作业平台、权重和数据。平台登录和资源授权由各自的环境提供。不要把凭证写进提示词、脚本或提交记录。

### 检查安装

在 AgentLoop 目录执行下面的离线检查。它们使用临时目录和测试数据，不启动 NPU 任务。

```bash
bash scripts/test_init.sh
python3 -B -m unittest discover -s skills/agentloop-train-opt/tests
python3 -B -m unittest discover -s skills/agentloop-train-profiling/tests
```

`init.sh` 注册总入口、[优化总原则](skills/agentloop-optimization-principles/SKILL.md)、六个领域和三个本地算子 Skill。它只检查项目内的 CANNBot 线索。需要生成或调优算子时，按[实机教程](docs/real-machine-test.md)核对 Triton 和 Ascend C 插件及其依赖。Triton 自动集成需要真实的 latency Index.md。Ascend C 和融合的自动集成仍需逐项核实。后文的 `install.sh` 和单批命令面向算子依赖安装与排障。

换模型时由 Agent 按[通用执行协议](skills/agentloop-train-opt/references/adapter.md)接入。每个长度独立建立基准，先做同配置重复对照，再做组合、拆分与复测。中断后可恢复。模型专属参数只供复核相同场景。

## 编排与领域入口

[训练调优总入口](skills/agentloop-train-opt/SKILL.md) 负责参数确认、定量诊断、领域分派、组合实验与整网验收。按项目级 init 注册，按实际证据加载相应 Skill。

| 领域 Skill | 负责 |
| --- | --- |
| [定量分析](skills/agentloop-train-profiling/SKILL.md) | 基线、原生 Level1 采集及完整目录校验、设备时间分解 |
| [并行策略](skills/agentloop-train-parallel/SKILL.md) | mesh、SP/EP/FSDP、token 口径及拓扑对照 |
| [计算算子](skills/agentloop-train-compute/SKILL.md) | 真实设备热点、独立分片多流、CANNBot 语言路由、单算子精度及性能 |
| [显存](skills/agentloop-train-memory/SKILL.md) | HBM、OOM、activation/optimizer swap、重计算 |
| [Free 消除](skills/agentloop-train-free/SKILL.md) | Host 下发、队列、stream/event 与阶段空档 |
| [通信掩盖与去除](skills/agentloop-train-communication/SKILL.md) | 进程组、通信绝对耗时与暴露、HCCL 下发、peer 等待、去除或掩盖 collective |

训练总入口根据实际 Profile 识别串行反向长尾，按[分片并发流程](skills/agentloop-train-compute/references/independent-streams.md)验证依赖和梯度，再比较相同调用规模下的并发时间与区间并集。筛选提速但未达绝对目标时，可用[复采证据](skills/agentloop-train-opt/references/adapter.md)继续提出候选，仍对照最初精度基线和已保留配置。

领域 Skill 内含可复用流程和 Qwen4 32K 场景证据。现有算子引擎继续承接具体算子任务；训练系统方案由 Agent 执行实验并验收。

## 目录

- `plugins/ops/engine/model_hotspot.py`：整网单批编排，prepare/tune/finish/run。
- `plugins/ops/engine/model_metrics.py`、`training_benchmark.py`：训练指标与验收。
- `plugins/ops/agents/profile-driven-opt-agent/`：Agent 入口定义。
- `skills/ops-skills/triton/profile-bottleneck-analyzer/`：热点识别。
- `skills/ops-skills/triton/triton-op-source-assembler/`：真实源码装配。
- `skills/ops-skills/triton/profile-driven-triton-opt/`：调优编排、产物契约、可选重构与整网接入文档。
- `skills/ops-skills/vendored-triton-op/`：CANNBot 调优依赖（本地安装，不提交生成的副本）。
- `scripts/vendor-triton-op-generator.sh`：上游安装与版本记录。

## 1. 安装

在具备 Python 3、Git、Node.js、实际 NPU 训练环境及 Agent CLI 的环境中：

```bash
cd AgentLoop
# 将 3 个本地 skill 和 6 个上游调优 skill 链接到实际训练仓的 Agent skill 目录
bash install.sh /path/to/model claude
# Codex 可改为 codex；也可只安装依赖，不投影：bash install.sh
```

安装器默认使用已有完整 vendor；不存在时调用原 vendor 脚本。可用 CANN_BOT_TAG、CANN_BOT_ROOT、CANN_BOT_SKILLS 固定上游版本。vendor 安装生成的版本信息见 VENDORED_TRITON.json；仓库已有清单仅表示历史快照，并不表示依赖已安装。若需要知识库，运行调优 Agent 前将 CANNBOT_KNOWLEDGE_ROOT 指向 cannbot-knowledge 的 knowledge 目录（见 vendor README）。安装不会覆盖目标仓已有同名 skill；冲突时请人工确认版本。

## 2. 配置训练

新增统一 Megatron / FSDP 训练接入，默认 20 step、前 10 step 训练预热、第 11 step profiler 预热、第 12–14 step 正式采集。FSDP 采用公共 TrainingHook，不区分 VeOmni / TorchTitan；Megatron 可使用原生 profiler 或同一个 Hook。详细接入见 [训练后端说明](skills/ops-skills/triton/profile-driven-triton-opt/docs/training-backend.md)，配置示例：[FSDP](skills/ops-skills/triton/profile-driven-triton-opt/docs/model-pass.fsdp.example.json) / [Megatron](skills/ops-skills/triton/profile-driven-triton-opt/docs/model-pass.megatron.example.json)。

以下为旧版分阶段命令配置（仍支持）：

复制 [model-pass.example.json](skills/ops-skills/triton/profile-driven-triton-opt/docs/model-pass.example.json) 至模型自己的配置目录，填写实际路径、profile_command、benchmark_command、source_map、workload。若使用自动 CLI 模式还必须配置 tune_command（支持 {request} 和 {prompt}）。

训练脚本负责真实开启/关闭框架 profiler，固定 checkpoint、数据、随机种子、并行策略、batch 和测量窗口。多 rank 产物使用 profile_subdir 指定统计 rank。source_map 需要提供真实源码，未匹配则跳过。具体环境变量及指标格式见 [整网单批接入说明](skills/ops-skills/triton/profile-driven-triton-opt/docs/model-hotspot-pass.md)。

## 3. 执行

```bash
python3 plugins/ops/engine/model_hotspot.py run --config /path/to/model-pass.json --out ./outputs
```

或分阶段：

```bash
python3 plugins/ops/engine/model_hotspot.py prepare --config /path/to/model-pass.json --out ./outputs
# 使用输出的 RUN_DIR，逐个让 Agent 执行 operators/op_*/prompt.txt
# 如果已配置 tune_command，也可执行：
python3 plugins/ops/engine/model_hotspot.py tune --run ./outputs/model_opt_xxx
python3 plugins/ops/engine/model_hotspot.py finish --run ./outputs/model_opt_xxx
```

已有 profile.zip 时可直接让 Agent 使用 profile-driven-triton-opt 的算子级入口；该入口不做整网回归。

## 4. 验收

热点按稳态 kernel 累计耗时占比排序（默认 3%，不是墙钟关键路径占比）。仅 strong 且有真实源码的算子进入调优。单算子默认目标 2x，真实用户源码为性能分母，官方 verifier/benchmark 为证据。合格补丁先试应用，再统一回归，训练异常、loss 超差或性能退化时回滚。整网只采集一次热点，无外层多轮寻优和 MFU 目标。

输出 model_report.md / model_report.json 及独立算子任务目录。未实测不填写整网收益。

## 5. 测试

```bash
python3 -m unittest discover -s plugins/ops/engine/tests -p 'test_*.py'
python3 -m pytest -q skills/ops-skills/triton/profile-bottleneck-analyzer/tests
# 安装 vendor 后可额外执行可选重构契约测试：
python3 skills/ops-skills/triton/profile-driven-triton-opt/scripts/test_restructure_contract.py
```

前两项为本地逻辑/合成数据测试，不代表真实 NPU 端到端性能验收。

新增训练采集与优化分流：Level1 / PipeUtilization / Text / record_shapes；MatMul MFU 与连续 Vector 融合候选见 [采集与分流契约](skills/ops-skills/triton/profile-driven-triton-opt/docs/training-backend.md#cannbot-profiling-采集契约与优化分流)。

算子优化不限定 Triton：按实际 dispatch 路由至 Triton 或 Ascend C，详见 [算子实现语言路由与融合原则](skills/ops-skills/triton/profile-driven-triton-opt/docs/operator-routing.md)。现有 Triton 自动集成路径保留，Ascend C 与融合生成任务单独交付并待图级验收。

## CANNBot 双插件执行入口（P0）

先使用对应的 Profiling 分析/prepare 生成任务，核实真实 dispatch、源实现、reference、输入形态以及融合数据依赖，再明确选取任务执行。安装真实的 CANNBot `triton-op-generator` / `tilelang2ascendc-ops-generator`，按当前上游版本配置 Agent CLI；执行器不猜测 CLI 参数，也不将退出码当作验收。

```json
{
  "commands": {
    "triton-op-generator": ["/path/to/your-triton-agent-wrapper", "{request}", "{prompt_file}"],
    "tilelang2ascendc-ops-generator": ["/path/to/your-ascendc-agent-wrapper", "{request}", "{prompt_file}"]
  },
  "timeout_seconds": 7200
}
```

上面的 wrapper 路径是待替换示例，非仓库自带命令。可使用真实 Agent CLI 的 argv；支持 {request}、{prompt}、{prompt_file}、{plugin}、{output_dir}、{model_root}。在任务目录执行，所以 Agent 需在该执行环境可发现所需插件。应使用隔离工作环境/只读原始模型源码，不授权任务直接修改原模型。

```bash
python3 plugins/ops/engine/dispatch_operator_tasks.py \
  --run /path/to/run --config /path/to/cannbot-cli.json --task task_000
```

任务来源：`generation_requests/task_*/request.json`。可重复 --task 逐个串行执行。每次执行生成独立 dispatch_*/command.log、dispatch.json，成功退出仅标记 CLI_COMPLETED_UNVERIFIED；仍需独立校验精度、性能及集成契约。该入口不会应用补丁，不证明实际插件执行正确，也不会自动回归。


## 端到端收益硬门禁

单算子收益不是交付目标；只有同真实 workload 下整网主指标出现超过噪声且达到预设最低门槛的正收益，精度及保护指标同时通过，才计入有效优化。无整网收益、退化或未验证均不得作为优化成功交付。详见 [端到端收益验收](docs/e2e-acceptance.md)。


## 单算子事务（当前执行原则）

每轮从当前已保留的模型版本出发，只选一个热点算子或一个不可拆分的融合算子组。AgentLoop 不干预 CANNBot 内部每一次代码迭代；由 CANNBot 自主执行分析、改写、精度与性能测量，按其退出条件交付最佳合格实现。整网只对该实现做独立对照；无需达到固定的单算子 2×/MFU 目标，只要满足单算子交付契约且实际整网收益超过预设噪声门槛、精度不劣化即可保留。失败或无收益回滚；下一候选必须以最新保留版本重新建立基线，禁止把多个算子的收益混在一起归因。此处为单个算子事务的接口。训练总入口负责跨轮自动派发、复扫及组合复测，参见[适配器协议](skills/agentloop-train-opt/references/adapter.md)。训练配置可选 target_operator（精确候选名称；融合用 operator_routes.json 的完整 name）；不指定则选择第一个可自动调优的 Triton 候选，其余标记 DEFERRED。生成/融合任务需要明确选定，当前仍需独立集成与回归，不能走现有 Triton finish 门禁。