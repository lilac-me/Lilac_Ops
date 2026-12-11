---
name: agentloop-train-memory
description: 诊断训练 HBM 容量、allocator、activation/optimizer swap、重计算及 OOM，验证显存和步速的取舍。
---

# 训练显存与 swap

1. 对齐同一拓扑和 workload，记录全 rank allocator allocated/reserved 峰值、驱动 HBM 最大使用量及采样范围、主机 pinned/pageable 内存。有 OOM 时记录首个 rank、训练阶段和实际失败分配。采样快照与 allocator 峰值采用各自口径。
2. 查实际驻留的参数、梯度、optimizer state、激活、通信 buffer、预取与 workspace。首个 optimizer step 以前优先看激活/临时 workspace/预取；状态分配以后再评估 optimizer state offload。区分稳态压力与第一步初始化峰值。
3. 对 activation swap 核对实际 checkpoint 层选择、边界 shape/dtype、D2H/H2D 和是否重叠。显存余量允许时，按实际每层驻留量逐步减少 swap；有压力时对照重计算、预取、activation residency 或状态 offload。按 PCIe DMA 区间并集估算传输覆盖，再结合 Host call 和 stream 归因。
4. 对照同工作量的步时、最大 HBM、长稳态或代表性长度的 OOM、CPU 带宽以及精度。以用户容量或吞吐目标判定，而非只看 reserved 下降。跨拓扑变化交回 [并行技能](../agentloop-train-parallel/SKILL.md)。

[Qwen4 32K 的 activation swap 对照](references/qwen4-32k.md)。
