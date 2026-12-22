---
name: agentloop-train-parallel
description: This skill should be used when the user wants to tune training DP, TP, PP, SP, EP, FSDP meshes, sharding or microbatch size under fixed token workloads.
---

# 训练并行策略

先读 [布局搜索与对照](references/layout-search.md)。默认从最少必要切分出发，先查可用的卸载和分块，再用单轴对照验证额外切分。优先减少未掩盖通信，同时检查绝对耗时、Free 和计算。以守住精度和容量后的完整步时决胜，性能接近时优先保留简单布局。

先与显存领域筛出能完成真实更新的布局。记录各方案的局部序列长度、矩阵维度、每卡专家数和行数分布、复制或分片的权重与激活、通信缓冲和可用余量。用 layout 单测拓扑后，交给总入口按新 profile 重做计算队列。即使设备算子同名，也要重新核对形状和派发。

1. 从实际进程读取 rank→mesh/主机映射。拆清 DP 副本、FSDP shard/replica、TP/PP、Ulysses/CP、EP 与模型专有 mesh。并行缩写和 collective 名称仅是线索。
2. 写清 global batch、MBS、梯度累积/每步 microbatch、padding、有效 loss token 与每 rank tensor shape。固定全局协议和有效工作量，按实际框架切分语义重新推导。不要把已经按 SP 分片的 token 再乘 SP，EP/PLE 也不能当额外数据副本。
3. 为候选列出计算形态、驻留显存、通信原语/消息尺寸、跨节点流量和 load skew 的变化。关闭 SP 时优先检查长序列激活、attention、loss 语义和 DP 变化；调整 EP 时先核对本地专家数、真实 rows 分布和 token dispatch/回收。
4. 单独对照拓扑以建立归因，再把兼容的算子、显存、队列和通信方案放入组合验证。报告有效配置和实跑窗口，并用 [显存技能](../agentloop-train-memory/SKILL.md) 检查最紧张的卡，使用 [通信技能](../agentloop-train-communication/SKILL.md) 核对新的暴露通信。

5. 若拓扑切换后第一个 loss 对齐、后续开始发散，先比较第一次更新前的梯度张量、归约分母、分片边界与更新后权重。同配置 A/A 在界内不能替代跨拓扑精度检查。

[历史案例](references/qwen4-32k.md)只供完成独立诊断后的非盲测复核。
