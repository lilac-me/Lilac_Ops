---
name: agentloop-train-communication
description: 诊断并消除或掩盖训练 collective 暴露，覆盖 HCCL、AllReduce、AllGather、ReduceScatter、AllToAll、peer 等待与多流通信。
---

# 训练通信掩盖与去除

1. 用 [定量分析](../agentloop-train-profiling/SKILL.md) 的 `collectives`，按 collective、进程组、rank 数、字节、dtype、阶段和调用点分桶。读取每桶的 `hosts` 分组和代表性 Host 链，结合实际 mesh 和 rank 映射确认 DP/FSDP、SP、EP 或 PLE 归属。报告通信区间并集与计算交集，各分桶的 exposed time 可能彼此重叠。
2. 对同组配对 rank 对齐同一次 collective，区分 peer 到达差、Host 下发、依赖、传输与缓冲区。单 rank 的小消息长尾需补相邻 rank 证据才能确定根因。
3. 按依赖先找可消除的通信：重复 metadata、checkpoint 重算的整数路由、等形分片下可等价替换的 collectives。保留分片语义、顺序、权重缩放、可微路径和不匹配输入的 fallback。需要掩盖时再评估 bucket/prefetch、非阻塞调用、不同 stream 与 event，核对跨 rank launch 顺序和 HBM 生命周期。HCCL 环境以进程实值为准。
   路由复用仅限同一次调用和对应的重算。确认包装器重建输入树后仍能读到同一份整数元数据，不能跨步或跨 microbatch 共用。验证请求、响应、真实反向和空分片，复采分别核对被省去的元数据交换和保留的可微通信。
4. 读取总入口 `comparison.collectives.buckets`。对照原始与候选的原语、实际进程组成员、rank 数、元素数、dtype、关联覆盖和完整调用链。分别检查目标桶移除和替代桶出现。同一父算子可能有其它尺寸的调用，不能以父算子子串匹配的总次数验收。跨布局先重映射进程组，不能只看组名。
   同时验证前反向、进程组安全、perf、HBM 和全 rank 整网步时；用同窗口复采证明次数、字节或覆盖确实变化。通信曝光变化、单 rank step 与吞吐分别报告。

5. 若反向先全归约再只保留本地切片，核实规约类型、各 rank 分片长度与顺序，验证按分片归约后的前向输出、真实梯度和更新。用同拓扑复采核对替代调用，区分并行组消失和同组通信改变。

[历史案例](references/qwen4-32k.md)只供完成独立诊断后的非盲测复核。
