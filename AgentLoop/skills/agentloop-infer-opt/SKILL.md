---
name: agentloop-infer-opt
description: Optimize vLLM-Ascend end-to-end inference with evidence-driven experiments, optional isolated multi-step exploration, adaptive multi-domain scheduling, CANNBot kernel verification and AISBench acceptance.
---

# 推理整网性能优化（V4）

从本文件的实际路径向上定位 AgentLoop 根目录（项目 init 使用符号链接）。遵循 [优化原则](../agentloop-optimization-principles/SKILL.md)。按用户指定的模型、精度、负载与探索范围执行。Codex 等外层 Agent 负责模型运行、热点发现、输入准备、集成验证和恢复；DeepSeek 等用户指定的优化模型通过已有 API/Agent CLI 调用原版 CANNBot 做数值实现与原版验证，外层不干扰其内层迭代。

**多轮入口。** 参考 [V4 接入说明](../../docs/v4-inference.md) 和当前 checkout 的真实命令。把用户给出的模型、精度、资源、流量、SLO、允许修改的范围和停止条件转为合同与配置。可信站点适配器已接通时优先使用 optimization_loop.py，复用同一账本，按反馈提出下一轮可证伪假设。模型只能提出已授权领域的实验，不能替换站点命令。先确认 A/A 和恢复路径。汇报以 summary.md、原始 AISBench 样本、实机命中和最终直接对照为准。缺少适配时指出具体缺项，保留单轮流程。

**按[默认优化路径](../agentloop-optimization-principles/SKILL.md#默认优化路径)选点。** 并行 → 下发 → 图 → 计算 → 通信 → PD → 池化 → 投机。先核对用户约束与基线。证据相当时按顺序选，有明确瓶颈时直接跳转，允许跳过、回访或扩展方向。无需逐项上机。系统方向参考 [agentloop-infer-system-opt](../inference-model-skills/system-optimization/agentloop-infer-system-opt/SKILL.md)。仅使用实际安装并核实的上游原子能力，不嵌套全局 workflow。

**更新前后都可以发现新机会。** 结合真实 trace 选择值得验证的假设。能安全热更时先确认各 rank 实际命中，否则重新捕图或重启。依据实测差异决定继续、换方向或停止。需先付出局部代价才能验证的组合可用[多步探索](../../docs/v3-adaptive-pool.md#多步探索)，只让最终组合参与正式验收。

**动态 Worker 调度**。按 [V3 接入说明](../../docs/v3-adaptive-pool.md) 在实际 API、编译、设备、时间和任务预算内生成计划。系统阶段可同时分析多个方向；运行时根据未掩盖的通信、Graph 回退、Host 同步、调度和 KV 压力等分配相应专项 Worker。算子阶段可并行多个相互独立的同领域热点。保持每个假设可追溯、独立目录和会话，按变更范围声明 changes_execution_shape。不得把会话数与设备槽数绑定，不预设三个任务。

使用单轮兼容入口时先 dry-run，再用 adaptive_pool.py 编排。每个任务在无设备条件下提案和可选离线编译，按需申请设备验证。系统 Worker 调用已核验的专项工具，算子 Worker 保持原版 CANNBot 验证标准。无分阶段命令时走 [V2 兼容派发](../../docs/v2-system-first.md)，整个 CLI 占用独立设备。无硬隔离时设备阶段串行。下列第 3、4 步中的算子专属规则仅适用于算子候选。

1. **建立可恢复的基线。** 复用现有 serving、benchmark、profiling skills，新模型/环境先做一次 [最小就绪检查](references/runtime-recovery.md#新模型或环境首次接入)，沿实际服务、测量和采集路径跑通就开始；同环境复用检查结果。冻结模型/权重、软件环境、物理机器、精度、请求及采样条件，记录基线的并行与 graph/cache 配置；用无 profiler 的 AISBench 建立基线。保存最初版本、各阶段当前保留版本、候选队列及结果到节点外。用户允许 config/dummy 性能实验时，按 [dummy 实验说明](references/dummy-performance.md) 执行并注明范围。
2. **按实际执行路径选点。** 选择算子时采集当前配置的真实 prefill/decode/mixed Shape。系统变化后只刷新受影响的证据。用 scheduler 与设备轨迹关联阶段，通过 `infer_profile_analyze.py --phase auto --phase-evidence …` 获取 prefill、decode、mixed 的耗时、调用数及形状分布。复杂 attention/MoE 计算核（如 SparseFlashMla、GMM）与其他合法融合机会一起按实测热点选点；不因复杂、CANN 内置或已有融合而排除。按用户授权的探索预算选择相互独立的优化点，用实现和验证结果判断优化能力，不先写策略报告或预测收益。缺真实输入、metadata 或 reference 先最小补采；受阻则记录缺项与补齐动作，保留候选并推进其他点，未尝试不算失败或无收益。同一点的反复打磨不计作新点。
3. **调用原版 CANNBot。** 每个 Worker 交付一个算子或最小融合组；多个 Worker 可并行探索：Triton 用 `triton-op-generator`，AscendC/CANN 原生用 `tilelang2ascendc-ops-generator`。核对实际安装入口和版本，交付源码（不可见时提供真实调用）、阶段/形状频次、dtype/stride/layout、真实原实现的完整性能基线、独立数值 reference、运行模式及设备。MoE GMM 补充真实每专家行数、group 编码和权重布局；attention 按实际接口补齐稀疏索引、有效长度、block table、mask 和 KV 布局等必要数据，不能仅凭 shape 造输入。记录原会话与执行身份；让优化模型自主迭代，外层不改写其数值实现；各 Worker 必须使用互不覆盖的任务目录与独立会话。交付必须走该插件原版 verify skills 及配套 benchmark，精度全过再测性能；外层补测不能替代。保留原始结果与实测产物，CLI 退出不等于验收通过。
4. **有收益就保留，否则复用原实现。** 按 [验证与收益记录](../../docs/e2e-acceptance.md) 检查精度、完整调用成本和真实 eager/graph 工作集。融合核对消费者、原地状态、中间舍入和通信依赖。精度通过且有实测收益，只在对应 phase/shape/mode 启用，并用执行证据确认命中；其余保留原分支，CANN 算子复用原 CANN 调用。局部收益登记适用范围，阶段收益保留为该阶段下一轮版本，不要求 prefill/decode 共用实现。精度失败立即撤回，独立候选无收益则恢复原实现。多步探索中仅允许通过保护检查的中间产物作为下一步输入；没有新证据不反复重试。
5. **并行探索、串行整网验收。** 多候选先进入 Validated Candidate Queue，使用 [serial_acceptance.py](../../plugins/ops/engine/serial_acceptance.py) 单 Writer 逐个对当前 incumbent 做隔离集成、独立 AISBench 及 Accept/Rollback；本工具只管理凭据和状态，不自动修改模型或运行 AISBench。没有明确整网收益则不进入默认保留组合；局部有效的候选单独归档。拒绝后必须实际恢复 incumbent 并提交 rollback receipt，才能继续下一个。 多 Worker 的候选先单独验收和记录，不能并发覆盖共享模型，也不能把各候选局部收益相加。 值得接入的候选用同一负载和验收协议的 AISBench 测阶段效果及整网增量；已有有效对照可直接复用。组合变更后和本轮收尾时，对照当前保留组合与最初基线，分别记录单算子、prefill、decode、mixed 和整网结果。只报实际测得的组合收益，不相加局部加速比。另一阶段的退化不能直接否决本阶段分支；定位并回退受影响路径，再测实际组合。无整网增益也保留已验证的局部适用点，继续下一热点。
6. **推进、恢复或收尾。** 复用同一 ledger。先看 dry-run 的 stop 和 blocked，再看 result.json 的 progress。方向进入 review 时对照其他机会，暂停后有新证据才回访，触及[全局边界](../../docs/v3-adaptive-pool.md#默认路径与停止条件)就停止扩展。 采纳改变执行路径后更新目标阶段的热点；未采纳时复用当前基线的队列，耗尽或证据过期才重采。异常按 [恢复流程](references/runtime-recovery.md) 处理：在已有授权内恢复资源和实验，沿用原会话与产物，不从头重做。达到用户的点数/时间/无进展边界后，完成必要对照、归档与任务自身的清理，再停止扩展；失败和无收益点也计入探索，不为凑成功数无限新增候选。

V3 通过 trial_runner.py 连接外部隔离部署、实测命中、精度和 AISBench 配对测量。未命中、精度失败或超时，使用 abort 进入待回滚，恢复确认前禁止下一次接入。看到 REPROFILE_REQUIRED 后先按新版本刷新真实证据。看到 QUARANTINED 后先检查进程、设备与账本，禁止无条件重跑。

用 [轻量记录](../agentloop-optimization-principles/references/decision-record.md) 维护同一份实验进度，已有等价 JSON/账本可直接复用。脚本入口和能力边界见 [README](../../README.md)；无需每轮重读设计文档或重建记录格式。
