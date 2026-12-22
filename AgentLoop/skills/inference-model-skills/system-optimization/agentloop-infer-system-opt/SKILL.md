---
name: agentloop-infer-system-opt
description: System-configuration exploration alongside operator optimization for vLLM-Ascend. Reuse installed CANNBot model-infer atomic skills without nesting its whole optimization workflow.
---

# 推理系统配置探索（V3）

本 Skill 由 [agentloop-infer-opt](../../../agentloop-infer-opt/SKILL.md) 调用，不独立开启第二个整网优化循环。Codex 是唯一 orchestrator。只在用户授权的实验服务/worktree 执行，不改生产服务。

## 按瓶颈选择实验

证据相当时遵循[默认优化路径](../../../agentloop-optimization-principles/SKILL.md#默认优化路径)。下列操作按需选用，可跳过、重排或扩展。发现通信开销，先考虑有没有必要让数据跨卡。怀疑切分过度时，可用相同卡数和请求对照 TP8 与 TP4×DP2，检查每个实例的权重副本、最忙 rank 的 HBM 峰值、KV 容量、GMM Shape、未掩盖通信和服务尾延迟。只有可行且未锁定时才试，不预判更小的 TP 一定更优。

热更新是缩短验证耗时的可选手段。策略更新要确认实际生效，图内变更需核实重新捕获和 Replay 命中，通信组和权重分片变更通常需要重建服务。无对应能力时走隔离重启。

1. **固定问题定义**：模型/权重、NPU 总卡数与拓扑、精度、目标请求集、ISL/OSL、并发、到达率、SLO、实际可用显存；保存无 profiler 的原始 AISBench 基线。
2. **并行策略探索**：以当前配置为基线，由 CANNBot `model-infer-parallel-analysis`（存在且完成版本核实时）分析 TP/EP/DP/PP 的可行组合。必要时调用 `model-infer-parallel-impl`，在独立实验环境实际执行。首先排除资源/正确性不满足者，再用同 workload AISBench 选择目标配置；不靠纯理论通信量直接定优。
3. **Graph / Multi-Stream**：在候选并行配置上检查 graph capture/replay、回退、调度空泡、HCCL 同步与计算通信重叠。按证据调用 `model-infer-graph-mode`、`model-infer-multi-stream`，必要时使用 `model-infer-perf-breakdown`。独立改动分别对照。有依赖的改动可作为一个假设在隔离分支中逐步测量，检查图命中和通信依赖正确性。
4. **冻结算子工作形态**：保存所选 topology、TP/EP/DP、scheduler/graph/cache、prefill/decode/mixed 的真实 Shape 频次及 dtype/stride/layout、相关 rank、源码映射。不能根据 TP/EP 公式臆造实际 GMM/attention 输入。
5. **交回主流程**：采集新配置 Profiling，按实际预算生成算子任务，再调用原版 CANNBot 的 Triton / Ascend C 生成优化和 verify/benchmark。并行配置变化后，旧 shape 的算子结果只能作为历史证据，不可自动迁移收益。

## 上游 atomic Skill 适配契约

当前仓库**不内置** CANNBot `model-infer-optimize` 的系统 Skill 源码，也不假设其最新路径、命令或参数稳定。首次调用前必须在已安装的 CANNBot checkout 中核对对应 SKILL.md、引用脚本、版本/commit、输入输出，以及对 vLLM-Ascend 的支持范围。若缺失，记录 `UPSTREAM_SKILL_UNAVAILABLE` 和具体缺项；不得冒充完成调优。可借助现有 Agent CLI 调用真实原子 Skill，不启动上游完整 SOTA workflow。

| 发现的证据 | 首选原子能力 | 必须交付的证据 |
| --- | --- | --- |
| 模型切分/通信/资源瓶颈 | model-infer-parallel-analysis (+ impl) | 真实配置、shape、卡数、精度、吞吐及显存 |
| Capture/Replay 失配或 eager 回退 | model-infer-graph-mode | 实际命中证据、graph 稳定性和延迟 |
| Stream 空泡、Notify 等待、通信暴露 | model-infer-multi-stream | Trace 因果链、同步合法性、重叠收益 |
| 组件归因不明确 | model-infer-perf-breakdown | 组件级占比与不能归属的部分 |
| KV/Cache 压力 | model-infer-kvcache（后续） | 真实容量、请求成功率、吞吐/尾延迟 |

## 验收和边界

- 独立候选分别测量。多步组合只报告组合收益，未做消融时不把收益归到某个子项。阶段指标和整网 AISBench 分开。
- 系统优化更改配置后，要重新建立受影响路径的合法基线。正式性能结果 profiler 关闭；冻结工作量并检查成功请求/token 数。
- 已收敛或用户固定并行策略时可以跳过该阶段，不把全量网格搜索变成强制前置。
- 多个系统候选可并发分析，但同卡性能对照需排队或使用真正隔离的设备。
- 产物必须可回退；未经正确性及整网验证的方案不进入保留组合。


## V3 专项 Worker

按 [调度契约](../../../../docs/v3-adaptive-pool.md) 向主控提供域、独立目标、request 路径、真实优先级依据和执行形态影响。多流、通信、Graph、Host、调度、显存和投机推理可以并行分析。对并行拓扑及会改变图、缓存布局或实际 Shape 的候选声明 changes_execution_shape。由统一调度器独占整组设备验证系统变更，接受后按影响刷新调度与设备证据。禁止多个 Worker 直接修改同一服务。
