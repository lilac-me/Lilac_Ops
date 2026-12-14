---
name: agentloop-train-opt
description: 编排大模型训练端到端调优。从真实训练基线和 profile 出发，按定量分析、并行、计算算子、显存、Free、通信领域执行，并复采和验收组合方案。
---

# AgentLoop 训练调优总入口

从本文件实际路径定位 AgentLoop 根目录，即 `skills/` 的父目录。先读 [优化总原则](../agentloop-optimization-principles/SKILL.md)，保存同一份 [决策记录](../agentloop-optimization-principles/references/decision-record.md)。以真实训练入口、checkpoint、数据、卡型、mesh、精度及用户目标为准。

模型和框架从工作区或用户提供的 trial 获取。只需给优化目标，不要求用户提供热点或候选开关。以同工作量、可复现的历史最佳为性能参照，用户给的绝对目标另立硬条件。案例里的模型名、mesh、shape、毫秒数和旋钮不作为默认值。

完整调优先读 [闭环执行与数据契约](references/closed-loop.md)。由 Agent 按 [换模型接入协议](references/adapter.md) 驱动 [run_loop.py](scripts/run_loop.py)，完成 measure、propose、verify、resources，继续到验收或明确的停止条件。单次冒烟、首个算子命中和生成计划都不能作为整轮完成。

## 从头运行和盲测

第一次扫描前不读历史案例、候选清单、既有热点结论或提示词中的建议答案。先从原生数据保存未筛选的证据和候选排序，再核对真实源码与可用开关。盲测全程隔离案例。初始配置、历史最佳、当前保留配置分别记账，回放旧证据与本轮新发现分开。历史最优单独验证能否复现。换起始配置时用 `--original` 绑定最初精度基线，不能将漂移的快版重设为正确答案。

## 阶段 0 · 确认范围与基线

使用 [定量分析](../agentloop-train-profiling/SKILL.md) 核对现有 profile 或补采。冻结同实际工作量的无 profiler 基准，记录主指标、数值和资源约束。预先冻结逐步 loss、梯度范数界限及重复次数。先验证同配置 A/A 和每步输入摘要，超界先修复控制。明确要求仅分析或核对时，基于已有证据完成该阶段及相应领域诊断。

图文任务先查数据与真实分支。纯文本 mock 只能验文本路径。按 [适配器契约](references/adapter.md) 启用 `require_real_images`，用真实样本覆盖更新后的反向、代表性图像密度和峰值。基线 OOM 时先保留失败位置与输入证据，交给 [显存技能](../agentloop-train-memory/SKILL.md) 恢复可运行基线。合成与真实场景分别报告，不能直接计算优化收益。

## 阶段 1 · 定量诊断并分派

先按 [定量分析的统一扫描](../agentloop-train-profiling/references/native-profile.md) 运行 `--scan-kernels`，无需指定热点。以 Computing、已/未重叠通信、Free、跨 shape kernel family、Host 父算子和归因覆盖率提出候选。用 [plan_round.py](scripts/plan_round.py) 生成全领域队列，逐项记录执行、延期或不适用及证据。按证据加载对应子 Skill：

| 证据或目标 | 交给 | 返回给总入口 |
| --- | --- | --- |
| 缺 profile、采样窗口、设备 shape/PMU 或统一计时口径 | [定量分析](../agentloop-train-profiling/SKILL.md) | 样本、基线、时间分解与候选定位 |
| mesh、SP/EP、分片、microbatch 或并行流水失衡 | [并行策略](../agentloop-train-parallel/SKILL.md) | 实际拓扑、工作量、跨域影响与拓扑对照 |
| 设备热点、串行反向长尾、低 MFU、GEMM/GMM 或融合 | [计算算子](../agentloop-train-compute/SKILL.md) | 原实现、形态、精度及 CANNBot/真机结果 |
| HBM、OOM、激活/optimizer swap、重计算或预取 | [显存](../agentloop-train-memory/SKILL.md) | 压力来源、各 rank 峰值、配置和容量/吞吐对照 |
| Free、Host 下发、stream/event、队列或阶段空档 | [Free 消除](../agentloop-train-free/SKILL.md) | 区间分桶、依赖归因和调度对照 |
| 通信累计耗时、长尾、逐层增长、暴露、慢 peer、冗余 collective 或多流掩盖 | [通信掩盖与去除](../agentloop-train-communication/SKILL.md) | 绝对耗时、暴露、调度路径、等待归因和复采结果 |

通信每轮独立检查两份队列。用 `communication_order` 中的索引读取 `domains.communication`。按 `kind=collective_absolute` 看累计耗时及单次 P50/P95/max，按 `kind=collective` 看未掩盖耗时，分别排序，不能只取混排前几项。完全掩盖的长尾也交通信领域处理。复采检查 `comparison.collectives.buckets` 与 `trials[].communication_review`。发生反向逐层变慢、绝对耗时增长或调度路径异常时，追到源头并试修，区分已验证的整网提速和未解决的通信问题。

跨领域候选共享同一 baseline、rank/step 和证据路径。改变拓扑时同时核对分片、容量、通信与下发空档。明显热点直接进入对应领域诊断。

## 阶段 2 · 实验与组合

按实际关键路径选择可归因的优化单元，写收益预告、假设和回滚条件。算子事务由计算 Skill 进入现有 CANNBot 流程。系统候选按需单项验证，允许把并行、算子、显存、下发和通信等兼容改动叠加测试；单项未过固定百分比可以参与组合。用组合实测记录净收益，不累加单项百分比。

## 阶段 3 · 复采、验收与归档

用同口径重采并自动复扫，核对改动实际生效。用独立、无 profiler 的整网窗口验收工作量、主指标、数值和 HBM 等保护指标，按 [整网验收](../../docs/e2e-acceptance.md) 记录保留、回滚或待验证。归档完整 profiling 目录、实测证据与最终配置；单项与组合结论分别记录。把可迁移经验补到对应领域参考。


## 阶段 4 · 决定下一轮

当组合比当前对照快但没达到绝对目标时，优先查看 `queue.diagnostic` 的复扫和剩余暴露，按新增证据构造完整候选。继续用原始 A0 和已保留的 A 验收，不将筛选样本升格为基线。

运行 [training_gate.py](scripts/training_gate.py)，把状态交回 plan_round。A/A 不稳先定位首处分叉。B 精度不合格即撤销并拆分组合。筛选通过后补齐至少三组独立 A/B，验证实际生效、完整复采及资源门禁。每次保留后还需核对最初基线，重排剩余候选并继续执行。达到目标、候选耗尽或预算用完才收尾，报告尚未闭合的验证。合成短程和真实收敛分别下结论。
