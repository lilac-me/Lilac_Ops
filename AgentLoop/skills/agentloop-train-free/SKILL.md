---
name: agentloop-train-free
description: This skill should be used when the user wants to reduce training timeline gaps, host launch stalls, pipeline bubbles, stream dependencies or optimizer tail latency.
---

# 训练 Free 与下发

1. 用 [定量分析](../agentloop-train-profiling/SKILL.md) 的同一完整 step，按 step 位置和间隙时长分桶。可用 <0.1、0.1–1、1–10、≥10 ms，优先看累计贡献大的桶；同时按 microbatch 切换、反向收尾、optimizer、pipeline phase 对齐。
2. 按 `gap_next_launch` 对齐所有时长桶。API 在间隙内开始时，`before_api_start_ms` 只统计间隙开始到 API 起点的部分。其余时间不能自动算作 Host 瓶颈。沿 `longest` 保留的连接 ID 核查长尾，缺失或多义关联单列。
   查看 `long_gap_context` 中 ≥10 ms 间隙结束后任务的 `next_host`，以及同一发起线程在间隙中点的 `midpoint_spans`。检查各 span 与空档的交集，嵌套事件不能相加。先发生的分配、填充、同步或 checkpoint 逻辑都可能比随后下发的算子更值得排查。关联只能定位线索，须结合跨 rank 对照与消融。不要通过关闭确定性或跳过未初始化内存保护来掩盖问题。
   从下一条设备任务沿 `TASK.connectionId → CANN_API` 和 Host 父事件定位 launch。间隙内才提交时追 CPU 准备、同步、线程调度和小算子序列；提前提交时追任务队列、stream/event 依赖和上游等待。相邻事件只提供线索。涉及某 rank 或 collective 时联动 [通信技能](../agentloop-train-communication/SKILL.md)。
   长间隙若集中在 checkpoint、分配或填充，交 [显存技能](../agentloop-train-memory/SKILL.md) 对照 Host 缓存周转。设备排序迁往 Host 后，还要计入双向复制、同步与 CPU 争用引入的空档。
3. 针对根因验证任务队列、调度、同步删除、多流或合法融合候选。环境开关需在实际训练进程核实；单看启动 shell 不足以确认。Fusion 优化交 [计算技能](../agentloop-train-compute/SKILL.md) 核对数据依赖。
4. 复采对照 Free 分桶、Computing、裸露通信和 HBM，同时测无 profiler 的整网步时。记录 Free 是否转移至另一个 stage/rank，以及步时变化能否复现。

5. 计算缩短后再查 Free 增量。用总入口 comparison 的 delta_ms 对照计算、裸通信、Free 变化。间隙增大时追下一条任务的提交时刻和依赖，不能把节省的计算时间全部算作步时收益。

## 通信等待和 Host 空档一起复查

当 check_wait_shift 触发或优化器尾部出现长空档，按同一个 rank 和实际优化步比较变化。用 host_memory.optimizer.free_overlap_ms 量化更新内 Free，另看 allocation_or_fill 与 Free 的交集。按全 rank 统计每步更新时长、状态字节、入队与完成时间，先取每步最慢卡再统计稳态分布。若耗时差跟随卡或进程，沿前序传输和后续小消息集合通信核查，不能把重叠的等待重复计费。

- 检查 CPU 允许集合、内存节点和设备映射。拓扑未知时不按编号推断亲和性。在计时窗口外，用相同大小与方向的固定页拷贝、多进程并发测量最慢卡和分布。分配 CPU 时限制在进程允许集合内，检查线程继承、核争用和真实放置。用独立进程复测后再试整网。换机重测，禁止复制旧绑核表。
- 更新阶段按批同步时，可在原总预算内比较双缓冲。每槽能容纳最大单参数全部状态，在途总量有界。按事件回收最旧批，最后一批拷回完成后再释放，保持更新顺序。验证多步参数、两个动量、更新次数与异常回退。逐步核对峰值、重试、最慢更新与后续同步点。

[历史案例](references/qwen4-32k.md)只供完成独立诊断后的非盲测复核。
