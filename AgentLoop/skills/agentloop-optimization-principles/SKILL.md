---
name: agentloop-optimization-principles
description: Shared decision rules for this AgentLoop inference branch. Use with agentloop-infer-opt to select bounded experiments, retain phase-specific improvements, measure whole-model gains, and resume or close work without repeating failed attempts.
---

# 推理优化原则（V3）

流程入口是 [agentloop-infer-opt](../agentloop-infer-opt/SKILL.md)。本文件只规定决策边界，不另起优化循环。

- **范围服从用户。** 模型、精度、优化模型、目标阶段和停止边界沿用已有授权；当前分支做推理系统与算子优化。BF16、卡数、候选数或某个模型的特殊形状不是所有实验的默认值。
- **系统决定形态，算子优化随后。** 优先在已知真实工作负载下收敛可行 TP/EP/DP 与 Graph/多流配置，再采集目标 prefill/decode/mixed Shape 做算子优化。固定或已证明合理的配置可以复用，不能强制全量搜索。系统配置改变时必须重新确认算子适用条件与性能证据。
- **多 Worker 探索，单一 owner 集成。** 按证据、资源和用户预算动态分配各领域独立任务，不预设固定 Top-K，允许多个 DeepSeek/CANNBot Worker 在隔离目录并行优化；每个 worker 对一个点自主多轮迭代。提案和离线编译与设备验证分开限流。NPU/Benchmark 必须真正资源隔离或串行，不能用并发噪声宣称加速。算子候选仍需原版 verify 与 benchmark；只有外层 Agent 能受控集成、整网验收和回滚。局部加速不能相加。
- **扫热点，尝试，有收益就用。** 运行模型 → 扫阶段热点 → 将复杂 attention/MoE 计算核与其他融合机会一起选点 → 原版 CANNBot 尝试 → 精度通过且有收益就按分支保留，否则复用该分支原实现（CANN 算子走原 CANN 调用）→ 下一个。输入和 reference 齐备就开始，不预判 CANNBot 能否优化，不把策略报告、全面关键路径证明或收益预测设为前置步骤。执行受阻、验证失败或收益异常时再补分析。累计 kernel 时间只用于捞热点，不冒充整网占比。
- **复杂内置计算核仍是候选。** MoE 与 attention 都纳入热点扫描；复杂、CANN 内置、已有融合或源码不可见，都不能单独作为排除计算算子的理由。缺输入/metadata/语义约定先最小补采；受阻时留在队列并记录具体缺项、补齐动作与恢复条件，不能反复用“复杂/缺约定”代替尝试。原任务对无关算子的限制不自动变成下一轮禁区；到探索边界仍未补齐则如实归档为未尝试。
- **区分计算与通信。** MoE dispatch/combine 等通算融合核不能仅凭名字或 AIV 类型当成纯计算；跨卡传输/同步主体不直接派给这两套计算 skills。可独立替换的重排、聚合等本地计算仍可入选，但须保留通信依赖，不能把等待时间算作可优化计算。
- **复用原版实现技能。** Triton → `triton-op-generator`；AscendC/CANN 原生 → `tilelang2ascendc-ops-generator`。Agent 核实真实 dispatch 和参考链，不能仅凭 kernel 名或 Core 类型判断语言。内建源码不可见时提供原调用与等价 reference，不冒称修改内建源码。外层选择、调度和验证；优化模型在原 skill 内自主多轮实现，不另造数值优化 skill，不逐轮干预。
- **验收走原版 verify skills。** Triton 使用 `triton-op-verifier`，AscendC 按实际安装插件的原生验证链执行。先精度全过，再用配套性能工具实测，保留命令、版本、原始结果和产物散列。禁止修改验证器、放宽标准、篡改 reference、删除失败用例或利用测试/计时特判制造通过与加速；自写补测只能补充，不能替代。详见 [验收规则](../../docs/e2e-acceptance.md#原版-verify-skills-是必经步骤)。
- **增量整网验收单 Writer。** 多 Worker 可独立 Verify/Benchmark，统一集成时每次只接入一个候选，相对当前已接受的整网 incumbent 对照 AISBench，精度/SLO/实际工作量全通过且收益超过波动才 ACCEPT，否则恢复 incumbent；局部正收益另存，不冒充整网收益。拒绝后需要实际 rollback 证据，配置/Shape/代码变更必须重新验证。
- **收益分层，分支保留。** 单算子/形状、阶段和整网分别记录。经过精度与实际模式验证的局部收益是有效候选；阶段收益保留到对应分支。prefill、decode、mixed 可以使用不同实现。整网对照必须做，但组合持平不能抹掉局部成果；局部收益也不能冒充整网突破。数值错误撤回受影响实现。
- **证据够用就推进。** 用真实原实现完整成本作性能基线，冻结实际测试产物；正式对照固定环境/工作量并关闭 profiler。可复现且超过实测波动才宣称收益，不设通用百分比或加速倍数门槛。保护指标由目标负载和已有用户约束决定。先做廉价筛选，再对值得接入的候选做服务验证；只在变化或疑点影响结论时扩大检查，复用仍有效的基线、trace 和结果。
- **持续恢复，有界结束。** 故障先在授权范围内修复并续接；环境改变重新做可比对照。负结果计入探索，重复调参不算新点。到达约定边界后归档并停止本任务的继续执行/恢复进程，不自动追加候选或申请资源。

维护一份 [轻量记录](references/decision-record.md)，不要求重复表格或预填未知收益。测量口径与工具限制见 [验证与收益记录](../../docs/e2e-acceptance.md)。这些是 Agent 的执行规范；不意味着仓库已有通用于任意模型的一键集成与自动验收器。
