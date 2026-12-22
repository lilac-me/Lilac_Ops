---
name: agentloop-opt
description: This skill should be used when the user requests end-to-end training or inference optimization, wants to optimize both for a model, or needs help choosing between the training and vLLM-Ascend V3 workflows.
---

# AgentLoop 训推优化

从本文件实际路径的上两级定位 AgentLoop。先确认优化对象、工作量、精度要求和资源预算，按已有任务、配置和用户目标选择流程。

| 用户目标 | 执行入口 | 整网口径 |
| --- | --- | --- |
| 训练、Step Time、训练 MFU、反向传播、梯度、显存 | [训练调优](../agentloop-train-opt/SKILL.md) | 在固定有效工作量下比较完整训练步与吞吐，核验 loss、梯度、更新、峰值显存 |
| vLLM-Ascend、服务吞吐、TTFT、TPOT、prefill、decode | [推理 V3](../agentloop-infer-opt/SKILL.md) | 使用固定请求集和 AISBench 基线，检查精度、尾延迟、成功率与 SLO |
| 同时优化两端 | 依次执行以上两个入口 | 两份独立基线、验收结果和回滚点 |

- 仅有模型名或算子名时，先从启动命令、作业和 trace 消歧。仍无法确定才询问。只做单算子任务时按原有算子工作流执行。
- 训练先做容量探测与切分回探，再按每个可行布局复扫各域。推理先收敛系统配置，再派发动态 Worker，串行验收每个候选。遵循[各自的决策规则](../agentloop-optimization-principles/SKILL.md)。
- 联合任务分别冻结训练和服务的版本、权重与输入。可共享候选源码和证据索引，必须在目标端重新验证形状、状态、精度和完整成本。训练产出的权重不会自动替换服务基线。
- 两端执行器和推理账本准备好后，可用 [agentloop.py](../../agentloop.py) 的 `both` 入口串行执行。训练请求暂停时保留请求路径，接回同一目录。已开始的推理按 V3 账本继续，避免重复投递。适配器必须在返回完成前释放所占设备。
- 分别交付训练、推理的基线、保留版本、可复现实测、未完成项和回滚方式。每端区分局部和整网收益，不合并两端加速比。缺少实机证据时标明未验证。
