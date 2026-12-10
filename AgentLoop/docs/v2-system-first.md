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

## 初始化

```bash
git clone --single-branch -b agentloop-infer-opt-v2 https://github.com/lilac-me/Lilac_Ops.git
cd Lilac_Ops/AgentLoop
bash init.sh project codex /path/to/vllm-ascend
cd /path/to/vllm-ascend
codex
```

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
