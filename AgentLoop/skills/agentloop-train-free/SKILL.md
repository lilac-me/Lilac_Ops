---
name: agentloop-train-free
description: 定位和减少训练时间线 Free、Host 下发间隙、设备队列/stream 依赖、流水线 bubble 和优化器尾部空档。
---

# 训练 Free 与下发

1. 用 [定量分析](../agentloop-train-profiling/SKILL.md) 的同一完整 step，按 step 位置和间隙时长分桶。可用 <0.1、0.1–1、1–10、≥10 ms，优先看累计贡献大的桶；同时按 microbatch 切换、反向收尾、optimizer、pipeline phase 对齐。
2. 从下一条设备任务沿 `TASK.connectionId → CANN_API` 和 Host 父事件定位 launch。间隙内才提交时追 CPU 准备、同步、线程调度和小算子序列；提前提交时追任务队列、stream/event 依赖和上游等待。相邻事件只提供线索。涉及某 rank 或 collective 时联动 [通信技能](../agentloop-train-communication/SKILL.md)。
3. 针对根因验证任务队列、调度、同步删除、多流或合法融合候选。环境开关需在实际训练进程核实；单看启动 shell 不足以确认。Fusion 优化交 [计算技能](../agentloop-train-compute/SKILL.md) 核对数据依赖。
4. 复采对照 Free 分桶、Computing、裸露通信和 HBM，同时测无 profiler 的整网步时。记录 Free 是否转移至另一个 stage/rank，以及步时变化能否复现。

[Qwen4 32K 的设备空档和任务队列案例](references/qwen4-32k.md)。
