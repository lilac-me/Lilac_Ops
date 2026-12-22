---
name: agentloop-optimization-principles
description: This skill should be used when planning, comparing or accepting AgentLoop experiments in training or vLLM-Ascend inference.
---

# AgentLoop 优化原则

统一固定工作量、原始版本、硬件拓扑、精度约束、时间预算和停止条件。单算子验收复用原版 CANNBot 验证与基准。完整链路单独实测，局部收益不能相加。每个候选保留可复现的证据与回滚点。

- **训练**按[训练规则](train.md)筛选关键路径，验证前反向、梯度与实际更新，填写[训练记录](references/train-decision-record.md)。
- **推理 V3**按[推理规则](infer.md)分阶段挑选热点，核对 KV 状态与服务约束，填写[推理记录](references/infer-decision-record.md)。推理不要求先出训练侧的收益预测。

联合任务在各自的工作目录内执行，基线、运行状态和验收结论独立保存。
