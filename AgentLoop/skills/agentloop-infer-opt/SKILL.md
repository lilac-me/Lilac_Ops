---
name: agentloop-infer-opt
description: Optimize vLLM-Ascend inference from measured hotspots using the original CANNBot skills. Use for automatic hotspot and fusion discovery, separate prefill/decode optimization, whole-model benchmarking, and recovery of interrupted experiments.
---

# 推理热点算子优化

从本文件的实际路径向上定位 AgentLoop 根目录（项目 init 使用符号链接）。遵循 [优化原则](../agentloop-optimization-principles/SKILL.md)。按用户指定的模型、精度、负载与探索范围执行。Codex 等外层 Agent 负责模型运行、热点发现、输入准备、集成验证和恢复；DeepSeek 等用户指定的优化模型通过已有 API/Agent CLI 调用原版 CANNBot 做数值实现与原版验证，外层不干扰其内层迭代。

1. **建立可恢复的基线。** 复用现有 serving、benchmark、profiling skills，新模型/环境先做一次 [最小就绪检查](references/runtime-recovery.md#新模型或环境首次接入)，沿实际服务、测量和采集路径跑通就开始；同环境复用检查结果。冻结模型/权重、软件、物理机器、并行、精度、graph/cache、请求及采样配置；用无 profiler 的 AISBench 建立基线。保存最初版本、各阶段当前保留版本、候选队列及结果到节点外。用户允许 config/dummy 性能实验时，按 [dummy 实验说明](references/dummy-performance.md) 执行并注明范围。
2. **扫热点，交给 CANNBot 尝试。** 用 scheduler 与设备轨迹关联阶段，通过 `infer_profile_analyze.py --phase auto --phase-evidence …` 获取 prefill、decode、mixed 的耗时、调用数及形状分布。复杂 attention/MoE 计算核（如 SparseFlashMla、GMM）与其他合法融合机会一起按实测热点选点；不因复杂、CANN 内置或已有融合而排除。按用户指定阶段一次尝试一个点，用实现和验证结果判断优化能力，不先写策略报告或预测收益。缺真实输入、metadata 或 reference 先最小补采；受阻则记录缺项与补齐动作，保留候选并推进其他点，未尝试不算失败或无收益。同一点的反复打磨不计作新点。
3. **调用原版 CANNBot。** 一轮交付一个算子或最小融合组：Triton 用 `triton-op-generator`，AscendC/CANN 原生用 `tilelang2ascendc-ops-generator`。核对实际安装入口和版本，交付源码（不可见时提供真实调用）、阶段/形状频次、dtype/stride/layout、真实原实现的完整性能基线、独立数值 reference、运行模式及设备。MoE GMM 补充真实每专家行数、group 编码和权重布局；attention 按实际接口补齐稀疏索引、有效长度、block table、mask 和 KV 布局等必要数据，不能仅凭 shape 造输入。记录原会话与执行身份；让优化模型自主迭代，外层不并行改写其数值实现或覆盖工作目录。交付必须走该插件原版 verify skills 及配套 benchmark，精度全过再测性能；外层补测不能替代。保留原始结果与实测产物，CLI 退出不等于验收通过。
4. **有收益就保留，否则复用原实现。** 按 [验证与收益记录](../../docs/e2e-acceptance.md) 检查精度、完整调用成本和真实 eager/graph 工作集。融合核对消费者、原地状态、中间舍入和通信依赖。精度通过且有实测收益，只在对应 phase/shape/mode 启用，并用执行证据确认命中；其余保留原分支，CANN 算子复用原 CANN 调用。局部收益登记适用范围，阶段收益保留为该阶段下一轮版本，不要求 prefill/decode 共用实现。失败或无收益就恢复该分支原实现、推进下一点；没有新证据不反复重试。
5. **整网必须测，按需聚合。** 值得接入的候选用同配置 AISBench 测阶段效果及整网增量；已有有效对照可直接复用。组合变更后和本轮收尾时，对照当前保留组合与最初基线，分别记录单算子、prefill、decode、mixed 和整网结果。只报实际测得的组合收益，不相加局部加速比。另一阶段的退化不能直接否决本阶段分支；定位并回退受影响路径，再测实际组合。无整网增益也保留已验证的局部适用点，继续下一热点。
6. **推进、恢复或收尾。** 采纳改变执行路径后更新目标阶段的热点；未采纳时复用当前基线的队列，耗尽或证据过期才重采。异常按 [恢复流程](references/runtime-recovery.md) 处理：在已有授权内恢复资源和实验，沿用原会话与产物，不从头重做。达到用户的点数/时间/无进展边界后，完成必要对照、归档与任务自身的清理，再停止扩展；失败和无收益点也计入探索，不为凑成功数无限新增候选。

用 [轻量记录](../agentloop-optimization-principles/references/decision-record.md) 维护同一份实验进度，已有等价 JSON/账本可直接复用。脚本入口和能力边界见 [README](../../README.md)；无需每轮重读设计文档或重建记录格式。
