---
name: agentloop-train-opt
description: 编排大模型训练端到端调优。从真实训练基线和 profile 出发，按定量分析、并行、计算算子、显存、Free、通信领域执行，并复采和验收组合方案。
---

# AgentLoop 训练调优总入口

从本文件实际路径定位 AgentLoop 根目录，即 `skills/` 的父目录。先读 [优化总原则](../agentloop-optimization-principles/SKILL.md)，保存同一份 [决策记录](../agentloop-optimization-principles/references/decision-record.md)。以真实训练入口、checkpoint、数据、卡型、mesh、精度及用户目标为准。

## 阶段 0 · 确认范围与基线

使用 [定量分析](../agentloop-train-profiling/SKILL.md) 核对现有 profile 或补采。冻结同实际工作量的无 profiler 基准，记录主指标、数值和资源约束。明确要求仅分析或核对时，基于已有证据完成该阶段及相应领域诊断。

## 阶段 1 · 定量诊断并分派

先按 [定量分析的统一扫描](../agentloop-train-profiling/references/native-profile.md) 运行 `--scan-kernels`，无需指定热点。以 Computing、已/未重叠通信、Free、跨 shape kernel family、Host 父算子和归因覆盖率提出候选。按证据和任务范围只加载适用的子 Skill：

| 证据或目标 | 交给 | 返回给总入口 |
| --- | --- | --- |
| 缺 profile、采样窗口、设备 shape/PMU 或统一计时口径 | [定量分析](../agentloop-train-profiling/SKILL.md) | 样本、基线、时间分解与候选定位 |
| mesh、SP/EP、分片、microbatch 或并行流水失衡 | [并行策略](../agentloop-train-parallel/SKILL.md) | 实际拓扑、工作量、跨域影响与拓扑对照 |
| 设备 kernel 热点、低 MFU、Sort、GEMM/GMM 或融合 | [计算算子](../agentloop-train-compute/SKILL.md) | 原实现、形态、精度及 CANNBot/真机结果 |
| HBM、OOM、激活/optimizer swap、重计算或预取 | [显存](../agentloop-train-memory/SKILL.md) | 压力来源、各 rank 峰值、配置和容量/吞吐对照 |
| Free、Host 下发、stream/event、队列或阶段空档 | [Free 消除](../agentloop-train-free/SKILL.md) | 区间分桶、依赖归因和调度对照 |
| 裸露通信、慢 peer、冗余 collective 或多流掩盖 | [通信掩盖与去除](../agentloop-train-communication/SKILL.md) | 通信归属、暴露与替换/消除证据 |

跨领域候选共享同一 baseline、rank/step 和证据路径。例如：关 SP 由并行负责，显存核查 32K 是否稳态可放下，通信复核 SP collective，Free 核查空档是否转移。明显热点直接进入对应领域诊断。

## 阶段 2 · 实验与组合

按实际关键路径选择可归因的优化单元，写收益预告、假设和回滚条件。算子事务由计算 Skill 进入现有 CANNBot 流程。系统候选按需单项验证，允许把并行、算子、显存、下发和通信等兼容改动叠加测试；单项未过固定百分比可以参与组合。用组合实测记录净收益，不累加单项百分比。

## 阶段 3 · 复采、验收与归档

用同口径重采并自动复扫，核对改动实际生效。用独立、无 profiler 的整网窗口验收工作量、主指标、数值和 HBM 等保护指标，按 [整网验收](../../docs/e2e-acceptance.md) 记录保留、回滚或待验证。归档完整 profiling 目录、实测证据与最终配置；单项与组合结论分别记录。把可迁移经验补到对应领域参考。
