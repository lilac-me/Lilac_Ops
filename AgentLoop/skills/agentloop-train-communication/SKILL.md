---
name: agentloop-train-communication
description: This skill should be used when the user wants to analyze HCCL collectives, rank skew, overlap and exposed communication time in training.
---

# 训练通信诊断、修复与掩盖

## 每轮必查

按[单次 100 ms 排查规则](../agentloop-train-profiling/references/long-calls.md)分别检查逻辑通信和调度任务。小消息等待尖峰要查到达差，长调度任务要查父通信与依赖，完全掩盖也不能跳过。

整网调优优先与计算一起检查 AllGather、ReduceScatter、AllToAll(V) 等通信。按实际原语分派，不能把全部整数消息、标量、名称含 reduce 的调用放到最后。AllReduce 仍按阈值留证和分析，单独针对它的优化默认排在后面。等待发生在 AllReduce 上时，若证据指向前序计算或其他通信，按该生产者的优先级处理。每轮都核对旧桶和新出现的单次长尾，保留绝对耗时、尾延迟和暴露的原始排名。

1. 用 [定量分析](../agentloop-train-profiling/SKILL.md) 的 `collectives`，按 collective、进程组、rank 数、字节、dtype、阶段和调用点分桶。读取每桶的 `hosts` 分组和代表性 Host 链，结合实际 mesh 和 rank 映射确认 DP/FSDP、SP、EP 或 PLE 归属。报告通信区间并集与计算交集，各分桶的 exposed time 可能彼此重叠。
2. 独立列出按累计耗时和未掩盖时间的排名。逐桶复核 calls、P50/P95/max，按时间顺序和 Host 链展开到层，分开前向、重算和反向。追查大桶、单次尖峰与持续增长，即使暴露为零。总量增长要分辨是调用变多还是单次变慢。暴露下降不能关闭绝对耗时异常。
3. 对同组配对 rank 对齐同一次 collective，区分 peer 到达差、Host 下发、依赖、传输与缓冲区。单 rank 的小消息长尾需补相邻 rank 证据才能确定根因。
4. 复核 HCCL 实际下发。在原生 DB 沿 `COMMUNICATION_OP.connectionId → CANN_API launch → 同线程内嵌 API.connectionId → TASK.globalTaskId → COMMUNICATION_SCHEDULE_TASK_INFO` 验证任务类型和 kernel，报告各桶覆盖率。环境变量记录期望，实际路径以任务证据为准。Insight 搜索 `reduce_scatterAicpuKernel`、`allgatherAicpuKernel` 等，查所有物理流。调度可早于通信区间，不能按时间重叠猜归属。缺少调度关联时按 `opId` 和 launch 连接检查 `direct_tasks`，用 Host API 复核。无独立证据标未知。调度 kernel、Host launch 和通信区间分别计时。

## 跨 rank 定位

核对同一运行、optimizer step、mesh、group 成员和各 rank 的证据。按主机内邻居、跨机对端及潜在慢 rank 选取配对。用 [align_collectives.py](scripts/align_collectives.py) 对齐同组原语，按顺序验证参数、算法与 Host 路径。若不同 rank 的组名、路径或顺序不同，先人工核实映射，不能按最近时间强配。

```bash
python3 scripts/align_collectives.py --op hcom_reduceScatter --group group_name_0 rank*.json > paired.json
```

- 以每个 rank 该原语首次开始为零点。对比各次相对开始和结束的离散度，反映到达节奏如何变化。未校时不能直接相减跨机时间戳。局部样本不能断言全组最慢 rank。
- 读原生 Transit、Wait、Synchronization。若开始时间渐分散、完成时间收敛且早到者等待增加，沿慢侧上游追查计算、数据分配、重算、Host 和依赖。用 Notify_Wait 的对端及传输阶段交叉验证，环上等待可能由其它 rank 传播。多流等待可能重叠。按同两次 collective 的开始时间截取每个 rank 的本地区间，用 OVERLAP_ANALYSIS 的计算、未掩盖通信、Free 解释节奏差，再沿 Host 链查同形算子。把传播到样本外的等待对端加入复采。
- 若同尺寸 Transit 增长，检查实际算法、链路、重试、并发争用和带宽。若下发异常，分开检查 Host launch、调度任务和前序 event。干预时只改有证据支持的变量，不靠延迟快 rank 来缩短计时。

### 区分慢通信和上游晚到

同时看多次同组通信时，可用一条已核实的全组同步通信结束点作共同参考，各 rank 仅做本地相对差。分别记录最早与最晚开始、结束离散度和等待。若抽样卡都在等，补齐全组，查晚到卡上一次通信结束到本次开始的计算、Free 和 Host 父调用。跨步核对内存重试与物理页申请、慢分片及更新尾部。分配重试分散在不同 rank 时，单卡 profile 可能只看到同步等待。变长 AllToAllV 的本地元素数可因分片不同而不同，跨配置须在相同 rank 逐条核对，不能当等量消息强配。

复采同时核实慢卡上游空档、全组到达差和通信绝对时长。若等待转移到下一次原语，继续检查中间的本地工作量与并发。

当未掩盖通信下降而 Free 上升，沿 [Free](../agentloop-train-free/SKILL.md) 与 [显存](../agentloop-train-memory/references/host-pool.md) 共同核对分配、换入换出和晚到卡。若大权重或多次小权重聚合主要在等对端，可按实际块顺序试验前向预取距离。先核对驻留与重分片时机、在途字节上界和逐块预取覆盖。复采检查调用次数与字节、等待和传输、慢卡到达差、下游通信和 Host Free。暴露减少但整步没有改善时继续追查等待去向。

## 修复与复验

1. 按依赖先找可消除的通信：重复 metadata、checkpoint 重算的整数路由、等形分片下可等价替换的 collectives。保留分片语义、顺序、权重缩放、可微路径和不匹配输入的 fallback。需要掩盖时再评估 bucket/prefetch、非阻塞调用、不同 stream 与 event，核对跨 rank launch 顺序和 HBM 生命周期。HCCL 环境以进程实值为准。
   路由复用仅限同一次调用和对应的重算。确认包装器重建输入树后仍能读到同一份整数元数据，不能跨步或跨 microbatch 共用。验证请求、响应、真实反向和空分片，复采分别核对被省去的元数据交换和保留的可微通信。
2. 读取总入口 `comparison.collectives.buckets`。对照原始与候选的原语、实际进程组成员、rank 数、元素数、dtype、关联覆盖和完整调用链。分别检查目标桶移除和替代桶出现。同一父算子可能有其它尺寸的调用，不能以父算子子串匹配的总次数验收。跨布局先重映射进程组，不能只看组名。
   同时验证前反向、进程组安全、perf、HBM 和全 rank 整网步时；用同窗口复采证明次数、字节或覆盖确实变化。逐桶复查绝对耗时、尾延迟、等待和暴露。对 `review=true` 的变化逐项解释，分开记录已修复、待补证或可复现的取舍。单次波动先复采。验收整网收益用无 profiler 的多轮配对，未证实的修复保留为待办。

3. 若反向先全归约再只保留本地切片，核实规约类型、各 rank 分片长度与顺序，验证按分片归约后的前向输出、真实梯度和更新。用同拓扑复采核对替代调用，区分并行组消失和同组通信改变。

[历史案例](references/qwen4-32k.md)只供完成独立诊断后的非盲测复核。
