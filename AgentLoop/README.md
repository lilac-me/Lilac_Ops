# AgentLoop Inference Optimization V4

面向 vLLM-Ascend 的多领域推理优化。沿用 [agentloop-infer-opt](skills/agentloop-infer-opt/SKILL.md) 单一入口与原版 CANNBot。默认按[并行 → 下发 → 图 → 计算 → 通信 → PD → 池化 → 投机](skills/agentloop-optimization-principles/SKILL.md#默认优化路径)寻找机会。明确瓶颈可优先验证，反复无收益时[换方向或停止](docs/v3-adaptive-pool.md#默认路径与停止条件)。可直接消除多余开销，也可在[隔离分支](docs/v3-adaptive-pool.md#多步探索)验证有依赖的多步改动。中间性能可退，最终组合仍须相对当前保留版取得明确收益。跨领域任务按优先级、在途数与近期接受情况分配会话，同时活跃的 Worker 数量可以超过设备数量。

## V4 多轮优化

[实机接入与协议](docs/v4-inference.md) · [控制器](plugins/ops/engine/optimization_loop.py) · [独立进程演示](plugins/ops/engine/tests/simulate_v4.py)

使用同一账本完成 A/A 校准、阶段 Profiling、假设选择、并发开发、串行验收、失败恢复和最终组合复测。可向外层模型开放指定方向的提案权限。部署、独立探测、真实 AISBench 和 Worker 需要现场命令。先离线检查，模拟数据只验证流程。

```bash
D=$(mktemp -d)/demo
python3 plugins/ops/engine/tests/simulate_v4.py --demo "$D"
cat "$D/run/summary.md"
```

## V3 单轮兼容入口

[动态 Worker 池与适配器接入](docs/v3-adaptive-pool.md) · [优化原则](skills/agentloop-optimization-principles/SKILL.md) · [验收标准](docs/e2e-acceptance.md) · [V2 兼容入口](docs/v2-system-first.md)

在 AgentLoop 目录先跑本机模拟，使用合成数据，无需 API 或 NPU。

```bash
python3 plugins/ops/engine/tests/simulate_pool.py --demo "$(mktemp -d)/demo"
```

- [adaptive_pool.py](plugins/ops/engine/adaptive_pool.py) 分开限制提案会话、离线编译和设备验证。任务可来自 parallel、host、scheduler、graph、kernel、communication、multi_stream、pd、pooling、memory 和 spec_decode，也支持显式配置的其他系统方向。
- [trial_runner.py](plugins/ops/engine/trial_runner.py) 在同一组设备上串行接入、检查命中和精度，校验配对 AISBench JSON/CSV，拒绝后调用恢复适配器。旧候选需按最新父版本重验，执行形态变化触发重采。
- 真实服务、硬隔离、CANNBot 和 AISBench 需接入本机可信命令。只有一体式算子 CLI 时保留原有 dispatch_operator_batch.py 入口。未接入的领域不能宣称已执行。

**Codex + DeepSeek 的分工：** Codex 读取主 skill，负责运行模型、识别热点、准备真实输入、接入候选、整网验证和异常恢复；DeepSeek 通过已有 API/Agent CLI 调用原版 CANNBot skills，自主完成算子实现和原版 verify/benchmark。复杂 attention/MoE 计算核与其他融合机会一起按热点尝试，有收益就按 prefill/decode 分支保留，否则复用原实现。优化模型版本和调用入口沿用用户配置，Codex 不另写一套数值优化流程或干扰内层迭代。

实机测试步骤及排障：[实机测试教程](docs/real-machine-test.md)。 正式整网性能验收优先采用 AISBench，现有 vLLM benchmark 用于采集与冒烟；V3 支持通过适配器调用配对回归。

采用**两个 CANNBot 算子插件各自的 init.sh + AgentLoop 自身 init.sh** 和 Agent 对话入口，完整安装步骤见 [V3 初始化](docs/v3-adaptive-pool.md#实机入口)。采用项目级 init + Agent 对话入口，支持 Codex、Claude Code 和 OpenCode。以下以 Codex 为例；不修改全局配置，不覆盖项目已有同名 Skill，不自动拉取 CANNBot 或安装 NPU 环境。

```bash
# 务必先分别安装原版 Triton 和 Ascend C 两套 CANNBot 插件（两次 init.sh），并核对版本/工具支持；此处只是 AgentLoop 第三次 init
cd /path/to/vllm-ascend
bash /path/to/Lilac_Ops/AgentLoop/init.sh project codex
# 或指定项目目录：
# bash /path/to/Lilac_Ops/AgentLoop/init.sh project codex /path/to/model
codex
```

在 Agent 中输入：

> 使用 agentloop-infer-opt V4，在实际设备、API 和时间预算内按默认路径选点。有明确瓶颈时优先处理，停滞时复用同一账本换方向或停止。检查基线中能消除的通信、同步和冗余计算，必要时尝试有前置条件的组合，按瓶颈变化决定下一步和停止时机。先核对本机适配器和隔离条件，算子复用原版 CANNBot Verify/Benchmark。逐个接入当前保留版本，确认执行命中、精度、AISBench 增益及 SLO，失败则恢复并核验。变更执行形态时先重采，达到探索边界后收尾。

Agent 负责按 Skill 编排内部脚本；用户无需手工拼接多个 Python 命令。实际启动参数、真实源码与 NPU 环境不能猜测。双插件仍需在相同 Agent 环境中提前按上游方式安装；init 仅提示项目本地依赖检测结果，不能验证 marketplace/global 安装或 NPU 可用性。现有 Triton 训练链路需要真实 latency Index.md（配置 latency_index）。当前生成/融合的自动集成与推理完整回归编排仍未闭合，不承诺一句话已能全自动完成所有优化。高级 Python 入口保留用于调试。

初始化脚本的本地 smoke test：`bash scripts/test_init.sh`。

## 系统配置与算子闭环

训练与推理分别维护独立工程。V3 延续 V2 的设计，将并行策略筛选、Graph/多流分析纳入主流程，并保留真实 Profiling → 热点/融合 → CANNBot Triton/Ascend C → 原版精度/性能验证 → 隔离集成 → 串行整网回归/回滚。系统原子 Skill 目前只有适配规范，尚未完成真实插件执行桥接；不把流程说明误称为已完成自动执行器。没有真实 NPU 联合测试与重复回归，不宣称稳定。

## 能力规划

| 场景 | 当前状态 |
| --- | --- |
| vLLM-Ascend 服务启动/停止/健康检查 | 从原 main 迁入 |
| 在线压测、参数寻优、分段 profiling | 从原 main 迁入，待实机核验 |
| phase/rank profile 分析、热点与语言路由 | 已提供独立入口；本次 BF16 case 已执行，仍需按目标后端适配 |
| Vector 融合、MatMul/GMM、Triton/Ascend C | 原版 CANNBot 调度及候选验证已在本 case 执行；集成依赖具体后端 |
| Attention 计算（含稀疏/已有融合核） | 与其他计算热点同流程，需补齐真实输入并验证 |
| 量化（W8A8/W4A8/FP8 等）、精度验收 | 规划 |
| KVCache/权重/资源池化、Cache 系统管理 | 规划 |
| PD 分离、跨实例 KV 传输与调度 | 规划 |
| 并行、Graph、多流与通信 | V2 已加入主 Skill 与系统优化路由规范；上游原子 Skill 调用与实机回归仍待打通 |

当前算子闭环复用原版 `triton-op-generator` 与 `tilelang2ascendc-ops-generator`，AgentLoop 负责实验编排、阶段接入和服务验证。其他 model-infer 专项能力仍属规划，需在扩展任务时核实实际入口，不嵌套第二套全局优化循环。

## 入口

所有命令从 AgentLoop 根执行。先阅读对应 Skill 并执行 --help 核对实际环境、参数和版本。迁移的脚本支持 SSH docker/direct/conda，需用户提供真实服务环境与工作负载，不自动操作生产服务。

```bash
python3 skills/inference-model-skills/deployment/vllm-ascend-serving/scripts/serve_start.py --help
python3 skills/inference-model-skills/performance-optimization/vllm-ascend-benchmark/scripts/bench_run.py --help
python3 skills/inference-model-skills/performance-optimization/ascend-profiling-collection/scripts/collect_torch_profile_case.py --help
```

压测固定模型、版本、拓扑、图模式、量化、输入输出长度、并发/到达率及缓存策略。正式 baseline 与 regression 均关闭 profiling。采集完成后把远端真实 profile 同步到分析环境；每个 rank 独立执行：

```bash
python3 plugins/ops/engine/infer_profile_analyze.py \
  --profile /path/to/copied_rank_profile \
  --rank 0 --phase unknown \
  --model-root /path/to/vllm-ascend \
  --out ./outputs/run_001_rank0
```

已有同一 rank 的调度索引时，使用 `--phase auto --phase-evidence /path/to/index.json`。索引包含 `source_rank`（原始 profiler 目录名）、`ep_rank` 和 `scheduler_ranges`。每条范围用 `enclosing_host_steps` 列出包围它的 ProfilerStep，并在 `scheduler` 中给出实际 rank 和 phase。分析器按能唯一归类的设备步分别生成 prefill、decode、mixed 排名和形状调用次数；`phase_steps.json` 记录每组使用的步。指定单个阶段可只分析该组。其它格式的人工阶段证据仍可随单阶段传入，输出会保留人工标记。使用 `--source-map` 传入真实 kernel→源码映射，再从 `requests/` 执行已核定的任务。

路由中的 `NEEDS_*_REVIEW` 表示 Agent 需要核实源码、reference 或数据流；按证据补齐 source-map 后继续，不自动转为人工审批。确实缺少环境或输入时先处理不依赖该项的候选。

采集默认开启 stack；必须另在实际 vLLM-Ascend worker 中确认 Level1 + PipeUtilization + record_shapes + Text。缺字段则失败，不伪造。单 rank 分析不是整服务关键路径分析。完整服务启动—采集—优化—回归的统一编排仍待建设。

## 设计与扩展

[推理系统设计](docs/inference-design.md)；[优化场景与验收](docs/optimization-domains.md)。独立推理分支不保留训练入口、训练配置、训练测试或训练 Agent。仅复用可移植分析与实现语言路由。安装 CANNBot 插件遵循实际上游版本，不使用训练专用 vendor 安装器。

## 本地逻辑测试

```bash
python3 -m pytest -q skills/ops-skills/triton/profile-bottleneck-analyzer/tests
python3 -m unittest discover -s plugins/ops/engine/tests
python3 -m unittest discover -s skills/inference-model-skills/deployment/vllm-ascend-serving/scripts/tests
python3 -m unittest discover -s skills/inference-model-skills/performance-optimization/ascend-profiling-collection/scripts/tests
```

这些是逻辑/合成测试，不能替代真实 NPU 服务验证。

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

任务来源：`requests/task_*/request.json`。此单任务入口每个 run 只选择一个 `--task`；V2 多任务入口为 `dispatch_operator_batch.py`。单任务下一个点使用独立 run，引用当前保留版本的有效基线和分析证据，不必因换目录重跑未改变的实验。每次执行生成独立 dispatch_*/command.log、dispatch.json，成功退出仅标记 CLI_COMPLETED_UNVERIFIED；仍需独立校验精度、性能及集成契约。该入口不会应用补丁，不证明实际插件执行正确，也不会自动回归。


## 验证、恢复与停止

局部、阶段和整网结果分别记录；prefill/decode/mixed 按实际适用条件保留不同实现。整网必须实测，但无需逐次内层迭代重跑，也不以组合持平抹掉局部成果。统一遵循 [验证与收益记录](docs/e2e-acceptance.md)。资源/连接故障在授权内恢复，解析失败优先复用原始证据；到达用户边界后关闭本任务继续执行和资源恢复循环，见 [恢复流程](skills/agentloop-infer-opt/references/runtime-recovery.md)。
