---
name: agentloop-train-compute
description: 定位训练真实算子及融合机会，按 shape、实现语言和关键路径做 CANNBot Triton 或 Ascend C 调优。覆盖 RepeatInterleave、Sort、RoPE、MatMul 和 MoE GMM。
---

# 训练计算算子

1. 优先使用总入口 `--scan-kernels` 的报告，也可独立运行 [rank_device_kernels.py](scripts/rank_device_kernels.py)。先看跨 shape 的 `kernel_families`，再读 shape 分桶、Host 分组和样例关联。检查调用少却占用长时间的 AI CPU/Vector kernel。用 `sample_connection_id`、Host 链及真实 dispatch 定位源码；关联不足时进一步查 torch_to_npu / CANN API。去交叠的区间排序用于筛选候选。
2. 按 [优化总原则](../agentloop-optimization-principles/SKILL.md) 写本轮决策。每个 CANNBot 事务选一个算子或不可拆分的融合子图，冻结实际原实现或完整原序列、真实输入、前反向 reference 和精度容差。对融合确认别名、外部消费者及训练梯度；对低利用率 GEMM/GMM 按真实 M/N/K、转置、layout、expert rows 和前后向分桶，按当前设备同 dtype 峰值算 MFU，单列 Cube MAC ratio。
3. 读 [算子语言路由](../ops-skills/triton/profile-driven-triton-opt/docs/operator-routing.md) 和按需 [整网算子接入](../ops-skills/triton/profile-driven-triton-opt/docs/model-hotspot-pass.md)。用 `model_hotspot.py prepare` 或已有 profile 定位候选。默认选择仅作建议，评审后可指定 `target_operator`，不一致时重新 prepare。已有 Triton 用 CANNBot triton-op-generator，配置已安装的真实 latency Index.md。Ascend C/CANN 原生或同语言融合走对应独立 generation request，按需用 `dispatch_operator_tasks.py`。
4. 由 CANNBot 在算子事务内自主迭代。用真实输出/梯度和真机 latency 验证，然后接回隔离整网。现有 Triton 单文件事务走 `finish`；Ascend C/融合多文件走独立集成与回归。算子收益、整网预测和整网实测分别记录。以成功执行的实际 kernel 和独立整网指标验收。

[Qwen4 32K 的 RepeatInterleave、Sort 与算力利用率案例](references/qwen4-32k.md)。
